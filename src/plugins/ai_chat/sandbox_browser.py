"""Import as gaoji_browser inside a conversation VM; no host credentials."""
# pyright: reportMissingImports=false, reportMissingModuleSource=false
# Guest-only libraries are installed by nix/guest/tools.nix, not on the host.
import asyncio
import logging
import os
from contextlib import suppress
from pathlib import Path
import shutil
import subprocess

# Bound the initial CDP connection attempt before starting Chromium.
INITIAL_BROWSER_CONNECT_TIMEOUT_MILLISECONDS = 2000
# Give a freshly started system service time to expose its CDP endpoint.
BROWSER_SERVICE_START_TIMEOUT_SECONDS = 30
# Allow a started service longer for its first CDP connection.
POST_START_BROWSER_CONNECT_TIMEOUT_MILLISECONDS = 5000
# Retry local Chromium startup with a short pause between connection attempts.
BROWSER_STARTUP_RETRY_INTERVAL_SECONDS = 0.25
# Keep each startup retry's CDP connection attempt brief.
BROWSER_STARTUP_CONNECT_TIMEOUT_MILLISECONDS = 1000
# Timeout and polling durations must be strictly positive.
POSITIVE_DURATION_THRESHOLD_SECONDS = 0
# Login verification is bounded to three minutes.
LOGIN_CHECK_TIMEOUT_SECONDS = 180
# Poll the site's authenticated state every three seconds by default.
LOGIN_CHECK_POLL_INTERVAL_SECONDS = 3
# Prevent callers from polling login state more often than this interval.
MAX_LOGIN_CHECK_POLL_INTERVAL_SECONDS = 10

logger = logging.getLogger(__name__)

_driver = _browser = None


async def _connect_browser():
    from playwright.async_api import async_playwright
    global _driver, _browser
    with suppress(OSError):
        await asyncio.to_thread(Path('/run/gaoji-browser.used').touch)
    if _browser is not None and not _browser.is_connected():
        _browser = None
        if _driver is not None:
            try:
                await _driver.stop()
            except Exception as error:  # noqa: BLE001  # report stale driver cleanup failure while reconnecting
                logger.warning('Browser driver stop failed error=%s', type(error).__name__)
            _driver = None
    if _browser is None:
        _driver = await async_playwright().start()
        try:
            _browser = await _driver.chromium.connect_over_cdp('http://127.0.0.1:9222', timeout=INITIAL_BROWSER_CONNECT_TIMEOUT_MILLISECONDS)
        except Exception:  # noqa: BLE001  # a failed direct CDP connection triggers the configured browser bootstrap
            if (os.geteuid() == 0 and await asyncio.to_thread(Path('/run/systemd/system').is_dir)
                    and shutil.which('systemctl')):
                result = await asyncio.to_thread(subprocess.run, ['systemctl', 'start', 'gaoji-browser.service'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=BROWSER_SERVICE_START_TIMEOUT_SECONDS)
                if result.returncode:
                    raise RuntimeError('Chromium 服务启动失败：' + result.stderr.decode(errors='replace').strip()) from None
                _browser = await _driver.chromium.connect_over_cdp('http://127.0.0.1:9222', timeout=POST_START_BROWSER_CONNECT_TIMEOUT_MILLISECONDS)
            else:
                profile = Path('/work/.gaoji/chromium')
                await asyncio.to_thread(profile.mkdir, parents=True, exist_ok=True)
                executable = shutil.which('chromium') or shutil.which('chromium-browser')
                if executable is None:
                    raise RuntimeError('Chromium 未安装，请安装 chromium 软件包。') from None
                log = (profile.parent / 'chromium.log').open('ab')
                await asyncio.to_thread(subprocess.Popen, [executable, '--headless', '--no-sandbox', '--disable-dev-shm-usage',
                    '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=9222',
                    '--user-data-dir=' + str(profile), 'about:blank'], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=log, start_new_session=True)
                log.close()
                for attempt in range(20):
                    await asyncio.sleep(BROWSER_STARTUP_RETRY_INTERVAL_SECONDS)
                    try:
                        _browser = await _driver.chromium.connect_over_cdp('http://127.0.0.1:9222', timeout=BROWSER_STARTUP_CONNECT_TIMEOUT_MILLISECONDS)
                        break
                    except Exception:
                        if attempt == 19:
                            raise
    return _browser


async def page():
    context = (await _connect_browser()).contexts[0]
    return context.pages[-1] if context.pages else await context.new_page()


async def search(engine, query):
    from sandbox_search import search as public_search
    return await public_search(engine, query, _connect_browser)


async def wait_for_login(check, *, timeout=LOGIN_CHECK_TIMEOUT_SECONDS, interval=LOGIN_CHECK_POLL_INTERVAL_SECONDS):  # noqa: ASYNC109  # enforces login-check deadline and returns its timeout result
    """A site-specific boolean check; neither QR disappearance nor cookies suffice."""
    if (type(timeout) not in (int,float) or not POSITIVE_DURATION_THRESHOLD_SECONDS<timeout<=LOGIN_CHECK_TIMEOUT_SECONDS
            or type(interval) not in (int,float) or not POSITIVE_DURATION_THRESHOLD_SECONDS<interval<=MAX_LOGIN_CHECK_POLL_INTERVAL_SECONDS):
        raise ValueError(f'登录检查最多{LOGIN_CHECK_TIMEOUT_SECONDS}秒，间隔必须大于0且不超过{MAX_LOGIN_CHECK_POLL_INTERVAL_SECONDS}秒。')
    deadline = asyncio.timeout(timeout)
    try:
        async with deadline:
            while True:
                authenticated = await check()
                if type(authenticated) is not bool:
                    raise TypeError('登录检查必须返回真实登录标志的布尔结果。')
                if authenticated:
                    return True
                await asyncio.sleep(interval)
    except TimeoutError:
        if not deadline.expired():
            raise
        return False


async def snapshot(current):
    tree = await current.locator('body').aria_snapshot()
    numbered = '\n'.join(f'{i}: {line}' for i, line in enumerate(tree.splitlines(), 1))
    return f'{await current.title()}\n{current.url}\n{numbered}'
