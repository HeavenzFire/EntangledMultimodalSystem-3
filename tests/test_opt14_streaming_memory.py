import unittest

from optimizations.opt14_streaming_memory import (
    RecordParseError,
    RecordTooLargeError,
    StreamingJSONLParser,
    parse_chunks,
)


class StreamingJSONLParserTests(unittest.TestCase):
    def test_chunk_boundaries_and_split_utf8(self):
        parser = StreamingJSONLParser()
        output = []
        for chunk in (b'{"name":"caf', b'\xc3', b'\xa9"}\n{"n":2}'):
            output.extend(parser.feed(chunk))
        output.extend(parser.finish())
        self.assertEqual(output, [{"name": "café"}, {"n": 2}])

    def test_crlf_and_blank_lines(self):
        self.assertEqual(
            list(parse_chunks([b'\r\n{"ok":true}\r\n\n'])),
            [{"ok": True}],
        )

    def test_rejects_oversized_record(self):
        parser = StreamingJSONLParser(max_record_bytes=4)
        with self.assertRaises(RecordTooLargeError):
            list(parser.feed(b'12345'))
        self.assertLessEqual(parser.buffered_bytes, 4)

    def test_reports_malformed_record_context(self):
        parser = StreamingJSONLParser()
        with self.assertRaises(RecordParseError) as caught:
            list(parser.feed(b'{bad}\n'))
        self.assertEqual(caught.exception.record_index, 0)
        self.assertEqual(caught.exception.byte_offset, 0)

    def test_final_record_without_newline(self):
        self.assertEqual(list(parse_chunks([b'{"last":true}'])), [{"last": True}])

    def test_feed_after_finish_and_reset(self):
        parser = StreamingJSONLParser()
        list(parser.finish())
        with self.assertRaises(RuntimeError):
            list(parser.feed(b'{}'))
        parser.reset()
        self.assertEqual(list(parser.feed(b'{}')), [])
        self.assertEqual(list(parser.finish()), [{}])


if __name__ == "__main__":
    unittest.main()
