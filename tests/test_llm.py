"""Tests for LLM JSON parsing and sub-question generation resilience."""

import unittest
from unittest.mock import patch

from src.llm import parse_json_dict_from_llm, parse_json_from_llm, strip_code_fence
from src.subquestions import (
    SubquestionGenerationResult,
    filter_semantically_duplicate_subquestions,
    generate_subquestions,
)


class TestParseJsonFromLlm(unittest.TestCase):
    def test_parses_valid_json(self):
        data = parse_json_from_llm('{"subquestions": ["q1", "q2"]}')
        self.assertEqual(data["subquestions"], ["q1", "q2"])

    def test_strips_code_fence(self):
        raw = '```json\n{"needs_sql": false}\n```'
        self.assertFalse(parse_json_from_llm(raw)["needs_sql"])

    def test_repairs_malformed_json(self):
        raw = '{"subquestions": ["What is the "best" stadium?", "q2"]}'
        data = parse_json_from_llm(raw)
        self.assertIn("subquestions", data)
        self.assertEqual(len(data["subquestions"]), 2)

    def test_raises_on_empty(self):
        with self.assertRaises(ValueError):
            parse_json_from_llm("   ")

    def test_strip_code_fence_only(self):
        self.assertEqual(strip_code_fence("```\n{}\n```"), "{}")


class TestParseJsonDictFromLlm(unittest.TestCase):
    def test_parses_dict(self):
        data = parse_json_dict_from_llm('{"expand": false}')
        self.assertFalse(data["expand"])

    def test_raises_on_garbage(self):
        with self.assertRaises(ValueError):
            parse_json_dict_from_llm("not json at all {{{")

    def test_raises_on_list(self):
        with self.assertRaises(ValueError):
            parse_json_dict_from_llm("[1, 2, 3]")


class TestGenerateSubquestionsParseFailure(unittest.TestCase):
    @patch("src.subquestions.chat")
    def test_returns_parse_failed_on_unparseable_json(self, mock_chat):
        mock_chat.return_value = "not json at all {{{"
        cluster = {
            "description": "test",
            "tables": [{"table_id": "T1", "title": "Stadiums", "columns": [], "description": ""}],
            "passages": [],
        }

        result = generate_subquestions(
            llm=object(),
            user_query="How many stadiums exist?",
            cluster=cluster,
            k=3,
            temperature=0.0,
        )

        self.assertEqual(result, SubquestionGenerationResult([], parse_failed=True))
        self.assertTrue(mock_chat.call_args.kwargs.get("json_mode"))

    @patch("src.subquestions.chat")
    def test_parse_failed_false_on_intentional_empty(self, mock_chat):
        mock_chat.return_value = '{"subquestions": []}'
        cluster = {
            "description": "test",
            "tables": [{"table_id": "T1", "title": "Stadiums", "columns": [], "description": ""}],
            "passages": [],
        }

        result = generate_subquestions(
            llm=object(),
            user_query="How many stadiums exist?",
            cluster=cluster,
            k=3,
            temperature=0.0,
        )

        self.assertEqual(result, SubquestionGenerationResult([]))

    @patch("src.subquestions.chat")
    def test_parse_failed_on_string_subquestions_field(self, mock_chat):
        mock_chat.return_value = '{"subquestions": "only one question"}'
        cluster = {
            "description": "test",
            "tables": [{"table_id": "T1", "title": "Stadiums", "columns": [], "description": ""}],
            "passages": [],
        }

        result = generate_subquestions(
            llm=object(),
            user_query="How many stadiums exist?",
            cluster=cluster,
            k=3,
            temperature=0.0,
        )

        self.assertEqual(result, SubquestionGenerationResult([], parse_failed=True))


class TestFilterSemanticallyDuplicateSubquestions(unittest.TestCase):
    @patch("src.subquestions.chat")
    def test_keeps_candidates_on_invalid_remove_indices_type(self, mock_chat):
        mock_chat.return_value = '{"remove_indices": 1}'
        candidates = ["q1", "q2", "q3"]
        result = filter_semantically_duplicate_subquestions(
            llm=object(),
            answered=["already asked"],
            candidates=candidates,
            temperature=0.0,
        )
        self.assertEqual(result, candidates)

    @patch("src.subquestions.chat")
    def test_skips_non_numeric_indices(self, mock_chat):
        mock_chat.return_value = '{"remove_indices": [1, "x", 2]}'
        result = filter_semantically_duplicate_subquestions(
            llm=object(),
            answered=["already asked"],
            candidates=["q1", "q2", "q3"],
            temperature=0.0,
        )
        self.assertEqual(result, ["q3"])

    @patch("src.subquestions.chat")
    def test_keeps_candidates_on_parse_failure(self, mock_chat):
        mock_chat.return_value = "not json"
        candidates = ["q1", "q2"]
        result = filter_semantically_duplicate_subquestions(
            llm=object(),
            answered=["already asked"],
            candidates=candidates,
            temperature=0.0,
        )
        self.assertEqual(result, candidates)


if __name__ == "__main__":
    unittest.main()
