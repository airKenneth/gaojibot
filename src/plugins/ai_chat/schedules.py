"""One table for reminders and scheduled background work, in Shanghai time."""
from datetime import datetime
import json
import time
from zoneinfo import ZoneInfo

from croniter import croniter

ZONE = ZoneInfo('Asia/Shanghai')
MINUTES_BETWEEN_RUNS = 60
# A check runs one command and usually no model, so it may run more often.
MINUTES_BETWEEN_CHECKS = 5


def next_time(*, at=None, cron=None, now, minutes_apart=MINUTES_BETWEEN_RUNS):
    if bool(at) == bool(cron):
        raise ValueError('请指定 at 或 cron 中的一个；时间按 Asia/Shanghai 解释。')
    if cron:
        if len(cron.split()) != 5:
            raise ValueError('cron 使用五段格式：分 时 日 月 星期。')
        iterator = croniter(cron, datetime.fromtimestamp(now, ZONE))
        minutes = list(range(60)) if iterator.expanded[0] == ['*'] else sorted(int(minute) for minute in iterator.expanded[0])
        if min((later - minute) % 60 or 60 for minute, later in zip(minutes, minutes[1:] + minutes[:1], strict=True)) < minutes_apart:
            raise ValueError(f'间隔不能短于 {minutes_apart} 分钟。例行任务每小时最多一次；带 check 的最多每 5 分钟检查一次。')
        return int(iterator.get_next(datetime).timestamp())
    value = datetime.fromisoformat(at)
    if value.tzinfo is None:
        value = value.replace(tzinfo=ZONE)
    timestamp = int(value.timestamp())
    if timestamp <= now:
        raise ValueError('提醒时间必须在未来。')
    return timestamp


class Schedules:
    def __init__(self, transaction, *, clock=time.time):
        self.transaction, self.clock = transaction, clock

    def create(self, cursor, source, *, text, kind='reminder', at=None, cron=None, check=''):
        if kind not in {'reminder', 'routine', 'turn'} or not text.strip():
            raise ValueError('请提供 reminder、turn 或 routine，以及具体内容。')
        if check and (kind != 'turn' or not cron):
            raise ValueError('check 只能配 kind=turn 和 cron。')
        now = int(self.clock())
        due = next_time(at=at, cron=cron, now=now, minutes_apart=MINUTES_BETWEEN_CHECKS if check else MINUTES_BETWEEN_RUNS)
        if check:
            source = source | {'check': check.strip()}
        cursor.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', ('schedule:' + source['actor_key'],))
        count = cursor.execute('SELECT count(*) AS n FROM schedules WHERE actor_key=%s AND cancelled_at IS NULL AND next_at IS NOT NULL',
                               (source['actor_key'],)).fetchone()['n']
        if count >= 20:
            raise ValueError('每人最多保留二十个提醒和例行任务，请先取消不需要的。')
        row = cursor.execute('''INSERT INTO schedules(scope_key,endpoint_key,actor_key,kind,text,next_at,cron,created_at,source_json)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *''', (source['scope_key'], source['endpoint_key'], source['actor_key'],
            kind, text.strip(), due, cron, now, json.dumps(source))).fetchone()
        return self.view(row)

    @staticmethod
    def view(row):
        return {key: value for key, value in dict(row).items() if key != 'source_json'} | {
            'check': json.loads(row['source_json']).get('check', ''),
            'next_time': datetime.fromtimestamp(row['next_at'], ZONE).isoformat() if row['next_at'] else None}

    def list(self, cursor, endpoint, actor):
        rows = cursor.execute('''SELECT * FROM schedules WHERE endpoint_key=%s AND actor_key=%s
            AND cancelled_at IS NULL AND next_at IS NOT NULL ORDER BY next_at''', (endpoint, actor)).fetchall()
        return [self.view(row) for row in rows]

    def cancel(self, cursor, endpoint, actor, schedule_id):
        row = cursor.execute('''UPDATE schedules SET cancelled_at=%s WHERE id=%s AND endpoint_key=%s AND actor_key=%s
            AND cancelled_at IS NULL RETURNING id''', (int(self.clock()), schedule_id, endpoint, actor)).fetchone()
        return row is not None
