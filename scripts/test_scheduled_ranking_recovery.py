"""Offline checks for scheduled ranking failover, including process restarts."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

from app.ranking.background_response import BackgroundRankingError, BackgroundRankingResponses


def answer(status, response_id='old'):
    return Obj(id=response_id, status=status, output_text=response_id, usage=None,
               error=Obj(code='server_error') if status == 'failed' else None)


class Provider:
    def __init__(self, status, cancellation, interrupt=False):
        self.status, self.cancellation, self.interrupt = status, cancellation, interrupt
        self.posts = self.streams = self.cancels = 0

    async def create(self, **kwargs):
        self.posts += 1
        assert kwargs['background']
        return answer(self.status)

    async def retrieve(self, response_id, **kwargs):
        return answer(self.status, response_id)

    async def cancel(self, response_id, **kwargs):
        self.cancels += 1
        assert response_id == 'old'
        self.status = self.cancellation
        return answer(self.status)

    @asynccontextmanager
    async def stream(self, **kwargs):
        assert self.status in ('cancelled', 'failed')
        assert kwargs['store'] and kwargs['input'] == 'snapshot' and not kwargs.get('background')
        self.streams += 1
        yield self

    async def __aiter__(self):
        yield Obj(type='response.created', response=answer('in_progress', 'new'))
        if self.interrupt:
            raise TimeoutError

    async def get_final_response(self):
        return answer('completed', 'new')


async def run(directory, provider, resume=False):
    runner = BackgroundRankingResponses(provider, directory, poll_seconds=0)
    runner.scheduled_recovery = True
    runner.require_existing_first = resume
    return (await runner.create(model='test', input='snapshot', store=False)).output_text


async def main():
    for initial, cancellation, expected in [
        ('queued', 'cancelled', 'new'), ('in_progress', 'completed', 'old'),
        ('failed', None, 'new'), ('completed', None, 'old'),
        ('queued', 'in_progress', None), ('cancelled', None, None),
    ]:
        with TemporaryDirectory() as root:
            directory = Path(root)
            provider = Provider(initial, cancellation)
            with patch('app.ranking.background_response.time.time', side_effect=[0, 601, 602, 603]):
                try:
                    result = await run(directory, provider)
                except BackgroundRankingError:
                    result = None
                assert result == expected, (initial, cancellation, result)
            if expected:
                assert await run(directory, provider, True) == expected
            assert provider.posts == 1 and provider.streams == int(expected == 'new')
            assert provider.cancels == int(cancellation is not None)
    with TemporaryDirectory() as root:
        directory = Path(root)
        provider = Provider('failed', None, True)
        for _ in range(2):
            try:
                await run(directory, provider, bool(provider.posts))
            except BackgroundRankingError:
                pass
            else:
                raise AssertionError('Interrupted or failed stream accepted')
        state = json.loads(next(directory.glob('*.json')).read_text())
        assert state['response_id'] == 'new' and state['previous']['response_id'] == 'old'
        assert provider.streams == provider.posts == 1
    print('PASS: scheduled failover, cancellation race, uncertain cancellation, no replay')


if __name__ == '__main__':
    asyncio.run(main())
