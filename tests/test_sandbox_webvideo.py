"""webvideo: one command from a link to a file. No real site is contacted."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from src.plugins.ai_chat import sandbox_webvideo as webvideo

DETAIL_URL = 'https://www.douyin.com/aweme/v1/web/aweme/detail/?TEST'


def answer(status, body=''):
    return SimpleNamespace(url=DETAIL_URL, ok=status == 200, text=AsyncMock(return_value=body))


def version(width, height, *, fps=30, rate=1, size=1000):
    return {'format': 'mp4', 'FPS': fps, 'bit_rate': rate,
            'play_addr': {'width': width, 'height': height, 'data_size': size, 'url_list': ['https://TEST_CDN/a']}}


NOT_FOUND_PAGE = 'https://www.douyin.com/jingxuan?previous_page=web_video_404_link'


NEVER_OPENS = object()


class BrowserError(Exception):
    pass


class Tab:
    def __init__(self, answers):
        self.answers, self.closed, self.handlers, self.opened = list(answers), False, {}, 0

    def on(self, event, handler):
        self.handlers[event] = handler

    async def goto(self, url, **_options):
        self.opened += 1
        self.handlers['framenavigated'](SimpleNamespace(url=url))
        self.handlers['response'](SimpleNamespace(url='https://www.douyin.com/other', ok=True))
        while self.answers:
            item = self.answers.pop(0)
            if isinstance(item, Exception):
                raise item
            if item is NEVER_OPENS:
                await asyncio.Future()
            if item is NOT_FOUND_PAGE:
                self.handlers['framenavigated'](SimpleNamespace(url=item))
                return
            self.handlers['response'](item)

    async def close(self):
        self.closed = True


class Reply(io.BytesIO):
    def __init__(self, body, length=None):
        super().__init__(body)
        self.headers = {'Content-Length': str(len(body) if length is None else length)}


class WebVideoTests(unittest.IsolatedAsyncioTestCase):
    async def detail(self, *answers):
        self.tab = tab = Tab(answers)
        shared = SimpleNamespace(context=SimpleNamespace(new_page=AsyncMock(return_value=tab)), close=AsyncMock())
        with patch.dict(sys.modules, {'gaoji_browser': SimpleNamespace(page=AsyncMock(return_value=shared)),
                                      'playwright.async_api': SimpleNamespace(Error=BrowserError)}):
            try:
                return await webvideo.douyin_detail('https://v.douyin.com/TEST/')
            finally:
                self.assertTrue(tab.closed)
                shared.close.assert_not_awaited()

    async def test_refusals_and_empty_answers_are_waited_out(self):
        found = json.dumps({'aweme_detail': {'aweme_id': 'TEST_1'}})
        self.assertEqual(await self.detail(answer(403), answer(200), answer(200, found)), {'aweme_id': 'TEST_1'})

    async def test_an_answer_lost_to_a_reload_does_not_block_the_next_one(self):
        lost, stuck = answer(200), answer(200)
        lost.text = AsyncMock(side_effect=BrowserError('TEST_RELOADED'))
        async def never():
            await asyncio.Future()
        stuck.text = never
        found = answer(200, json.dumps({'aweme_detail': {'aweme_id': 'TEST_1'}}))
        with patch.object(webvideo, '_BODY_TIMEOUT_SECONDS', .01):
            self.assertEqual(await asyncio.wait_for(self.detail(lost, stuck, found), 5), {'aweme_id': 'TEST_1'})

    async def test_not_found_after_refusals_is_opened_again_not_called_deleted(self):
        found = answer(200, json.dumps({'aweme_detail': {'aweme_id': 'TEST_1'}}))
        detail = await asyncio.wait_for(self.detail(answer(403), NOT_FOUND_PAGE, found), 5)
        self.assertEqual((detail, self.tab.opened), ({'aweme_id': 'TEST_1'}, 2))

    async def test_a_deleted_video_is_reported_without_waiting(self):
        gone = json.dumps({'aweme_detail': None, 'filter_detail': {'filter_reason': 'TEST_GONE'}})
        with self.assertRaisesRegex(webvideo.VideoError, '没有这个作品.*TEST_GONE'):
            await asyncio.wait_for(self.detail(answer(200, gone)), 5)

    async def test_a_page_that_never_answers_is_given_up_after_two_openings(self):
        with patch.object(webvideo, '_DETAIL_TIMEOUT_SECONDS', .01), \
                self.assertRaisesRegex(webvideo.VideoError, '打开 2 次'):
            await self.detail(answer(403))
        self.assertEqual(self.tab.opened, 2)

    async def test_a_page_that_never_opens_is_called_a_network_problem(self):
        closed = 'Page.goto: net::ERR_CONNECTION_CLOSED at https://v.douyin.com/TEST/'
        for failures, reason in (((NEVER_OPENS, NEVER_OPENS), '秒没有响应'),
                                 ((BrowserError(closed + '\nCall log:'), BrowserError(closed)), 'ERR_CONNECTION_CLOSED')):
            with patch.object(webvideo, '_DETAIL_TIMEOUT_SECONDS', .01), \
                    self.assertRaisesRegex(webvideo.VideoError, f'没打开.*{reason}.*网络') as raised:
                await self.detail(*failures)
            self.assertNotIn('人工验证', str(raised.exception))
            self.assertEqual(self.tab.opened, 2)

    async def test_a_connection_dropped_once_is_opened_again(self):
        found = answer(200, json.dumps({'aweme_detail': {'aweme_id': 'TEST_1'}}))
        self.assertEqual(await self.detail(BrowserError('net::ERR_CONNECTION_CLOSED'), found), {'aweme_id': 'TEST_1'})

    def test_the_best_version_that_can_be_sent_is_chosen(self):
        best = version(1920, 1080, fps=60, rate=5)
        others = [version(1280, 720, rate=9), version(1920, 1080, fps=30, rate=9), version(1920, 1080, fps=60, rate=2),
                  version(3840, 2160, size=webvideo.MAX_BYTES + 1), {**version(3840, 2160), 'format': 'dash'}]
        self.assertIs(webvideo.best_version({'video': {'bit_rate': [*others, best]}}), best)
        for detail, reason in (({'images': [1], 'video': {}}, '图文'), ({'video': {}}, '没有给出'),
                               ({'video': {'bit_rate': others[3:4]}}, '200 MiB')):
            with self.assertRaisesRegex(webvideo.VideoError, reason):
                webvideo.best_version(detail)

    def test_a_download_cut_short_moves_to_the_next_address(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / 'a.mp4'
            with patch.object(webvideo, 'urlopen', side_effect=[OSError('TEST_SSL'), Reply(b'half', 8), Reply(b'complete')]):
                webvideo.download(['TEST:1', 'TEST:2', 'TEST:3'], target)
            self.assertEqual(target.read_bytes(), b'complete')
            with patch.object(webvideo, 'urlopen', side_effect=[Reply(b'half', 8)]), \
                    self.assertRaisesRegex(webvideo.VideoError, '4/8'):
                webvideo.download(['TEST:1'], target)
            self.assertEqual([item.name for item in Path(directory).iterdir()], ['a.mp4'])

    def test_only_real_douyin_hosts_use_the_browser(self):
        for url in ('https://v.douyin.com/TEST/', 'https://www.iesdouyin.com/share/video/1', 'https://douyin.com/video/1'):
            self.assertTrue(webvideo.is_douyin(url))
        for url in ('https://notdouyin.com/1', 'https://douyin.com.example.com/1', 'https://example.com/?u=douyin.com'):
            self.assertFalse(webvideo.is_douyin(url))

    def test_one_command_returns_the_file_and_what_it_is(self):
        with TemporaryDirectory() as directory:
            clip = Path(directory) / 'clip.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=10:duration=1',
                            '-pix_fmt', 'yuv420p', str(clip)], check=True)
            detail = {'aweme_id': 'TEST_1', 'desc': 'TEST 标题', 'author': {'nickname': 'TEST_AUTHOR'},
                      'video': {'bit_rate': [version(64, 48)]}}
            output = io.StringIO()
            with patch.object(webvideo, 'OUTPUT', Path(directory) / 'videos'), \
                    patch.object(webvideo, 'douyin_detail', AsyncMock(return_value=detail)), \
                    patch.object(webvideo, 'urlopen', return_value=Reply(clip.read_bytes())), \
                    contextlib.redirect_stdout(output):
                webvideo.main(['https://v.douyin.com/TEST/'])
            result = json.loads(output.getvalue())
            self.assertTrue(Path(result.pop('path')).is_file())
            self.assertEqual(result, {'title': 'TEST 标题', 'author': 'TEST_AUTHOR', 'seconds': 1.0, 'width': 64, 'height': 48,
                                      'fps': 10.0, 'codec': 'h264', 'has_audio': False, 'bytes': clip.stat().st_size})

    def test_other_sites_report_what_yt_dlp_said(self):
        failed = subprocess.CompletedProcess([], 1, '', 'ERROR: TEST_REASON')
        errors = io.StringIO()
        with TemporaryDirectory() as directory, patch.object(webvideo, 'OUTPUT', Path(directory)), \
                patch.object(webvideo.subprocess, 'run', return_value=failed), contextlib.redirect_stderr(errors), \
                self.assertRaises(SystemExit) as stopped:
            webvideo.main(['https://example.com/TEST'])
        self.assertEqual(stopped.exception.code, 1)
        self.assertIn('TEST_REASON', errors.getvalue())


if __name__ == '__main__':
    unittest.main()
