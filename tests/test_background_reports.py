"""Text report parsing is deliberately narrow; it never executes report contents."""
import unittest

from src.plugins.ai_chat.adapters.qq_official.renderer import render_plan
from src.plugins.ai_chat.background_reports import report_notice, text_report
from src.plugins.ai_chat.message_ir import MessageBody, TextNode
from src.plugins.ai_chat.platform_types import AccountKey, EndpointKey


REPORT = ('结果：成功\n[纯文本报告 v1]\n'
          '结论 1: TEST conclusion, do not rewrite.\n证据 1: https://example.test/source 2026-01-01\n'
          '结论 2: TEST second finding.\n证据 2: /work/code.py:12 未核实\n[/纯文本报告]')


class BackgroundReportTests(unittest.TestCase):
    def test_preserves_each_conclusion_and_paired_evidence(self):
        parsed = text_report(REPORT)
        self.assertEqual(parsed['conclusions'], ['结论 1: TEST conclusion, do not rewrite.', '结论 2: TEST second finding.'])
        self.assertEqual(parsed['evidence'], ['证据 1: https://example.test/source 2026-01-01',
                                              '证据 2: /work/code.py:12 未核实'])
        self.assertEqual(text_report(REPORT.replace('结果：成功', '结果：部分完成'))['outcome'], '结果：部分完成')

    def test_blank_lines_between_findings_are_ignored(self):
        spaced = REPORT.replace('\n结论 2:', '\n\n结论 2:').replace('\n[/纯文本报告]', '\n \n[/纯文本报告]') + '\n\n'
        self.assertEqual(text_report(spaced), text_report(REPORT))

    def test_a_long_report_is_delivered_and_says_what_did_not_fit(self):
        def report(count, size):
            pairs = ''.join(f'结论 {n}: {"字" * size}\n证据 {n}: /work/TEST.md:{n} {"据" * size}\n' for n in range(1, count + 1))
            return f'结果：成功\n[纯文本报告 v1]\n{pairs}[/纯文本报告]'

        endpoint = EndpointKey(AccountKey('qq-official', 'TEST_APP', 'test'), 'private', 'TEST_USER')
        for count, size, left in ((9, 130, 0), (15, 60, 0), (40, 400, 23), (1, 9000, 1)):
            with self.subTest(count=count, size=size):
                notice = report_notice(9, report(count, size))
                self.assertEqual(notice.count('结论 '), count - left)
                self.assertEqual(f'还有 {left} 条结论' in notice, bool(left))
                self.assertNotIn('据据', notice)
                self.assertEqual(render_plan(MessageBody((TextNode(0, notice),)), endpoint).status, 'ready')

    def test_damaged_text_report_never_falls_back_to_model_tools(self):
        for report in (REPORT + '\nTEST extra instruction', REPORT.replace('\n', '\r\n')):
            self.assertIn('格式不完整', report_notice(9, report))
            self.assertNotIn('TEST extra instruction', report_notice(9, report))
        self.assertIsNone(report_notice(9, '结果：成功\n附件报告'))

    def test_rejects_incomplete_oversized_misnumbered_and_appended_reports(self):
        for report in (REPORT + '\nTEST host note', REPORT.replace('证据 2:', '证据 1:'),
                       REPORT.replace('结论 2:', '结论 3:'), REPORT.replace('证据 2: /work/code.py:12 未核实\n', ''),
                       REPORT.replace('结果：成功', '结果：失败'),
                       REPORT.replace('结论 1:', '结论 1：'), REPORT.replace('\n', '\r\n'),
                       REPORT.replace('[/纯文本报告]', '')):
            with self.subTest(report=report[:80]):
                self.assertIsNone(text_report(report))
