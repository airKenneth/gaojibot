"""webvideo URL: save a public web video under /work/videos, in the best quality that can be sent."""
# pyright: reportMissingImports=false, reportMissingModuleSource=false
# Guest-only libraries are installed by nix/guest/tools.nix, not on the host.
import argparse
import asyncio
from contextlib import suppress
from http.client import HTTPException
import json
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

OUTPUT = Path('/work/videos')
# QQ refuses larger files, so a bigger version could be watched but not sent.
MAX_BYTES = 200 * 1024 * 1024
# One opening of the page, with the retries Douyin makes by itself; usually answers in 3-7 seconds.
_DETAIL_TIMEOUT_SECONDS = 15
# Opening it over and over is what makes Douyin start blocking, so give up early and say so.
_DETAIL_ATTEMPTS = 2
_BODY_TIMEOUT_SECONDS = 5
# Bounds one silent connection, not the whole download.
_DOWNLOAD_STALL_TIMEOUT_SECONDS = 30
# Stays under the shell tool's five-minute maximum.
_YT_DLP_TIMEOUT_SECONDS = 270
_FFPROBE_TIMEOUT_SECONDS = 20
_HEADERS = {'Referer': 'https://www.douyin.com/',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36'}


class VideoError(ValueError):
    pass


def is_douyin(url):
    host = urlsplit(url).hostname or ''
    return any(host == name or host.endswith('.' + name) for name in ('douyin.com', 'iesdouyin.com'))


async def _read_answer(responses):
    """The detail, or None once the page gave up. Only Douyin's own answer counts as a missing video."""
    from playwright.async_api import Error as BrowserError
    while (response := await responses.get()) is not None:
        body = ''
        # The page reloads itself during the browser check, which can lose a body or leave it hanging.
        with suppress(BrowserError, TimeoutError):
            async with asyncio.timeout(_BODY_TIMEOUT_SECONDS):
                body = await response.text() if response.ok else ''
        answer = json.loads(body) if body else {}
        if answer.get('aweme_detail'):
            return answer['aweme_detail']
        if missing := answer.get('filter_detail'):
            raise VideoError(f"抖音说没有这个作品，可能已删除或不公开（{missing.get('filter_reason')}）")
    return None


async def douyin_detail(url):
    """Read the detail the page loads for itself. No cookies are read, and only our own tab is touched."""
    from gaoji_browser import page
    from playwright.async_api import Error as BrowserError
    tab = await (await page()).context.new_page()
    responses = asyncio.Queue()
    tab.on('response', lambda response: responses.put_nowait(response)
           if '/aweme/v1/web/aweme/detail/' in response.url else None)
    # After enough refusals the page shows "not found" even for a video that exists, so open it again.
    tab.on('framenavigated', lambda frame: responses.put_nowait(None) if 'web_video_404_link' in frame.url else None)
    opened, failure = False, f'{_DETAIL_TIMEOUT_SECONDS} 秒没有响应'
    try:
        for _ in range(_DETAIL_ATTEMPTS):
            while not responses.empty():
                responses.get_nowait()
            with suppress(TimeoutError):
                async with asyncio.timeout(_DETAIL_TIMEOUT_SECONDS):
                    try:
                        await tab.goto(url, wait_until='commit', timeout=0)
                    except BrowserError as error:
                        failure = str(error).splitlines()[0]
                        continue
                    opened = True
                    if detail := await _read_answer(responses):
                        return detail
        if not opened:
            raise VideoError(f'抖音网页 {_DETAIL_ATTEMPTS} 次都没打开（{failure}），是网络没连上，还没到抖音检查访问那一步')
        raise VideoError(f'打开 {_DETAIL_ATTEMPTS} 次都没拿到视频信息，抖音可能在限制访问或要求人工验证，过一会儿再试')
    finally:
        with suppress(TimeoutError):
            async with asyncio.timeout(_BODY_TIMEOUT_SECONDS):
                await tab.close()


def best_version(detail):
    if detail.get('images'):
        raise VideoError('这是图文作品，不是视频，请用浏览器打开看图')
    versions = [item for item in (detail.get('video') or {}).get('bit_rate') or []
                if item.get('format', 'mp4') == 'mp4' and (item.get('play_addr') or {}).get('url_list')]
    fitting = [item for item in versions if (item['play_addr'].get('data_size') or 0) <= MAX_BYTES]
    if not fitting:
        raise VideoError('每个清晰度都超过 200 MiB' if versions else '页面没有给出视频地址')
    return max(fitting, key=lambda item: (item['play_addr'].get('width', 0) * item['play_addr'].get('height', 0),
                                          item.get('FPS') or 0, item.get('bit_rate') or 0))


def download(urls, target):
    partial = target.with_name(target.name + '.part')
    failure = None
    try:
        for url in urls:
            try:
                size = 0
                with urlopen(Request(url, headers=_HEADERS), timeout=_DOWNLOAD_STALL_TIMEOUT_SECONDS) as response, \
                        partial.open('wb') as file:
                    expected = int(response.headers.get('Content-Length') or 0)
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise VideoError('视频超过 200 MiB')
                        file.write(chunk)
                if not size or (expected and size != expected):
                    raise OSError(f'只收到 {size}/{expected} 字节')
                partial.replace(target)
                return
            except (OSError, HTTPException) as error:
                failure = error
        raise VideoError(f'{len(urls)} 个下载地址都失败，最后一次：{failure}')
    finally:
        partial.unlink(missing_ok=True)


def from_douyin(url):
    detail = asyncio.run(douyin_detail(url))
    target = OUTPUT / f"douyin-{detail['aweme_id']}.mp4"
    download(best_version(detail)['play_addr']['url_list'], target)
    return target, detail.get('desc') or '', (detail.get('author') or {}).get('nickname') or ''


def from_other_site(url):
    result = subprocess.run(
        # H.264 at the same size and frame rate: many phones can't play AV1.
        ['yt-dlp', '--no-playlist', '-S', 'res,fps,vcodec:h264', '--max-filesize', str(MAX_BYTES), '--merge-output-format', 'mp4',
         '-o', str(OUTPUT / '%(extractor)s-%(id)s.%(ext)s'), '--print', 'after_move:%(.{title,uploader,filepath})j', '--', url],
        capture_output=True, text=True, timeout=_YT_DLP_TIMEOUT_SECONDS)
    if result.returncode or not result.stdout.strip():
        raise VideoError(result.stderr.strip()[-600:] or 'yt-dlp 没有下载到文件，可能超过 200 MiB')
    info = json.loads(result.stdout.splitlines()[-1])
    return Path(info['filepath']), info.get('title') or '', info.get('uploader') or ''


def describe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
        'format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate', '-of', 'json', str(path)],
        capture_output=True, check=True, timeout=_FFPROBE_TIMEOUT_SECONDS)
    info = json.loads(result.stdout)
    picture = next((item for item in info['streams'] if item['codec_type'] == 'video'), None)
    if picture is None:
        raise VideoError('下载到的文件里没有画面')
    frames, per = map(int, picture['avg_frame_rate'].split('/'))
    return {'seconds': round(float(info['format']['duration']), 1), 'width': picture['width'], 'height': picture['height'],
            'fps': round(frames / per, 2) if per else None, 'codec': picture['codec_name'],
            'has_audio': any(item['codec_type'] == 'audio' for item in info['streams']), 'bytes': path.stat().st_size}


def fetch(url):
    if not url.startswith(('http://', 'https://')):
        raise VideoError('只接受 HTTP(S) 链接')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path, title, author = (from_douyin if is_douyin(url) else from_other_site)(url)
    return {'path': str(path), 'title': title, 'author': author, **describe(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(fetch(args.url), ensure_ascii=False))
    except (VideoError, subprocess.SubprocessError) as error:
        parser.exit(1, f'视频下载失败：{error}\n')


if __name__ == '__main__':
    main()
