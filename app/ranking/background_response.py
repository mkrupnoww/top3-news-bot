"""Долгое ранжирование: фоновый запрос, ограниченное восстановление и локальный checkpoint."""
import asyncio
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace

from openai import APIConnectionError, APIStatusError


class BackgroundRankingError(RuntimeError):
    """Результат фонового запроса не завершён; повторный POST запрещён."""


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_namespace(v) for v in value]
    return value


class BackgroundRankingResponses:
    def __init__(self, resource, directory: Path, *, poll_seconds=10, deadline_seconds=1800):
        self.resource, self.directory = resource, directory
        self.poll_seconds, self.deadline_seconds = poll_seconds, deadline_seconds
        self.require_existing_first = False
        self.scheduled_recovery = False
        self._primary_seen = False

    async def _stream_once(self, kwargs, previous, save, *, repair):
        # The old ID must never become eligible for another replacement after a crash.
        state = dict(status='creating', transport='stream', created_at=time.time(),
                     previous=previous)
        save(state)
        print(f"[ranking] streaming replacement for {previous['response_id']}", flush=True)
        try:
            async with asyncio.timeout(360 if repair else 720), self.resource.stream(
                **{**kwargs, 'store': True, 'max_output_tokens': 30000,
                   'reasoning': {'effort': 'low'}}, timeout=120
            ) as stream:
                async for event in stream:
                    if event.type == 'response.created':
                        state.update(response_id=event.response.id, status=event.response.status)
                        save(state)
                        print(f"[ranking] stream accepted: {event.response.id}", flush=True)
                response = await stream.get_final_response()
                state.update(response_id=response.id, status=response.status)
                if response.status == 'completed':
                    self._complete(state, response, save)
                else:
                    save(state)
                return state, response
        except Exception as exc:
            state['stream_error'] = type(exc).__name__
            save(state)
            raise BackgroundRankingError(
                f"Stream interrupted; no replay: {state.get('response_id')}"
            ) from exc

    @staticmethod
    def _complete(state, response, save):
        state.update(status='completed', completed={
            'output_text': response.output_text, 'usage': response.usage,
            '_request_id': getattr(response, '_request_id', None)})
        save(state)

    async def _cancel_pending(self, state, save):
        response_id = state['response_id']
        state['cancel_requested'] = True
        save(state)
        print(f'[ranking] deadline reached; requesting cancellation: {response_id}', flush=True)
        try:
            result = await self.resource.cancel(response_id, timeout=20)
        except (APIConnectionError, APIStatusError):
            # Completion racing cancellation, or a lost cancellation receipt.
            result = await self.resource.retrieve(response_id, timeout=20)
        if result.id != response_id or result.status in ('queued', 'in_progress'):
            raise BackgroundRankingError(f'Cancellation not confirmed: {response_id}')
        return result

    async def create(self, **kwargs):
        repair = self._primary_seen
        self._primary_seen = True
        key = sha256(json.dumps(kwargs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.directory / f'{key}.json'

        def save(state):
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(state, ensure_ascii=False, default=lambda v:
                v.model_dump() if hasattr(v, 'model_dump') else vars(v)))
            temporary.chmod(0o600)
            temporary.replace(path)

        with (self.directory / f'{key}.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise BackgroundRankingError('Background ranking already has an active reader') from error
            state = json.loads(path.read_text()) if path.exists() else None
            if self.require_existing_first:
                if not state or not state.get('response_id'):
                    raise BackgroundRankingError('Recovery requires saved response ID; new POST forbidden')
                self.require_existing_first = False
            if state and state.get('completed'):
                return _namespace(state['completed'])
            if state and not state.get('response_id'):
                raise BackgroundRankingError(f'Unknown POST outcome; inspect checkpoint {path}')
            if state is None:
                state = {'status': 'creating', 'created_at': time.time()}
                save(state)  # Сохраняется ДО POST; неизвестный исход не переигрывается.
                response = await self.resource.create(**{**kwargs, "background": True, "store": True, "timeout": 60})
                state.update(response_id=response.id, status=response.status)
                save(state)
                print(f'[ranking] background response saved: {response.id}', flush=True)
            else:
                response = None
                print(f"[ranking] resume background response: {state['response_id']}", flush=True)
            deadline = time.monotonic() + self.deadline_seconds
            while True:
                if response is not None:
                    status = response.status
                    if response.id != state['response_id']:
                        raise BackgroundRankingError('Unexpected ranking response ID')
                    if state.get('status') != status:
                        state.update(status=status)
                        save(state)
                        print(f'[ranking] {response.id}: {status}', flush=True)
                    can_replace = self.scheduled_recovery and state.get('transport') != 'stream'
                    if (can_replace and status in ('queued', 'in_progress')
                            and time.time() - state['created_at'] >= (300 if repair else 600)):
                        response = await self._cancel_pending(state, save)
                        continue
                    server_error = getattr(getattr(response, 'error', None), 'code', None)
                    if can_replace and (
                        (status == 'failed' and server_error == 'server_error')
                        or (status == 'cancelled' and state.get('cancel_requested'))
                    ):
                        state.update(error_code=server_error, usage=getattr(response, 'usage', None))
                        state, response = await self._stream_once(kwargs, state, save, repair=repair)
                        if state.get('completed'):
                            return response
                        continue
                    if status == 'completed':
                        self._complete(state, response, save)
                        return response
                    if status not in ('queued', 'in_progress'):
                        state.update(status=status, error=str(getattr(response, 'error', None)),
                                     incomplete_details=str(getattr(response, 'incomplete_details', None)))
                        save(state)
                        raise BackgroundRankingError(f"Background response {state['response_id']} ended: {status}; {state.get('error')}; {state.get('incomplete_details')}")
                if time.monotonic() >= deadline:
                    raise BackgroundRankingError(f"Polling deadline; resume response {state['response_id']} from {path}")
                await asyncio.sleep(self.poll_seconds)
                try:
                    response = await self.resource.retrieve(state['response_id'], timeout=30)
                except (APIConnectionError, APIStatusError) as error:
                    # A stored stream can be invisible until the final event.
                    transient = (408, 429, 404) if state.get('transport') == 'stream' else (408, 429)
                    if isinstance(error, APIStatusError) and error.status_code not in transient and error.status_code < 500:
                        raise
                    state.update(last_read_error=type(error).__name__)
                    save(state)
                    response = None
                    print(f"[ranking] transient GET error; keep response {state['response_id']}: {type(error).__name__}", flush=True)
