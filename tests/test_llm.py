"""Tests for LLM JSON parsing and sub-question generation resilience."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm import (
    _ensure_embedding_env_vars,
    _has_embedding_credentials,
    _resolve_credentials,
    parse_json_dict_from_llm,
    parse_json_from_llm,
    strip_code_fence,
)
from src.subquestions import (
    SubquestionGenerationResult,
    filter_semantically_duplicate_subquestions,
    generate_subquestions,
)


class TestResolveCredentials(unittest.TestCase):
    _LLM_ENV = {
        "LLM_API_KEY": "test-key",
        "LLM_API_BASE": "https://api.example.com/v1",
    }

    def _clear_llm_env(self):
        return patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "",
                "LLM_API_BASE": "",
                "EMBEDDING_API_KEY": "",
                "EMBEDDING_API_BASE": "",
            },
            clear=False,
        )

    def test_shell_exports_without_dotenv(self):
        with self._clear_llm_env():
            with patch("src.llm._ENV_FILE") as env_file:
                env_file.is_file.return_value = False
                with patch.dict(os.environ, self._LLM_ENV, clear=False):
                    api_key, api_base = _resolve_credentials("openai")
        self.assertEqual(api_key, "test-key")
        self.assertEqual(api_base, "https://api.example.com/v1")

    def test_missing_exports_and_dotenv_raises(self):
        with self._clear_llm_env():
            with patch("src.llm._ENV_FILE") as env_file:
                env_file.is_file.return_value = False
                with self.assertRaises(RuntimeError) as ctx:
                    _resolve_credentials("openai")
        self.assertIn("export", str(ctx.exception).lower())

    def test_loads_credentials_from_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "LLM_API_KEY=from-file\nLLM_API_BASE=https://file.example.com/v1\n",
                encoding="utf-8",
            )
            with self._clear_llm_env():
                with patch("src.llm._ENV_FILE", env_file):
                    api_key, api_base = _resolve_credentials("openai")
        self.assertEqual(api_key, "from-file")
        self.assertEqual(api_base, "https://file.example.com/v1")

    def test_shell_exports_override_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "LLM_API_KEY=from-file\nLLM_API_BASE=https://file.example.com/v1\n",
                encoding="utf-8",
            )
            with patch("src.llm._ENV_FILE", env_file):
                with patch.dict(os.environ, self._LLM_ENV, clear=False):
                    api_key, api_base = _resolve_credentials("openai")
        self.assertEqual(api_key, "test-key")
        self.assertEqual(api_base, "https://api.example.com/v1")

    def test_vllm_uses_defaults_without_credentials(self):
        with self._clear_llm_env():
            with patch("src.llm._ENV_FILE") as env_file:
                env_file.is_file.return_value = False
                api_key, api_base = _resolve_credentials("vllm")
        self.assertEqual(api_key, "EMPTY")
        self.assertEqual(api_base, "http://127.0.0.1:8000/v1")

    def test_embedding_exports_without_dotenv(self):
        embedding_env = {
            "EMBEDDING_API_KEY": "embed-key",
            "EMBEDDING_API_BASE": "https://embed.example.com/v1",
        }
        with self._clear_llm_env():
            with patch("src.llm._ENV_FILE") as env_file:
                env_file.is_file.return_value = False
                with patch.dict(os.environ, embedding_env, clear=False):
                    _ensure_embedding_env_vars()
                    self.assertTrue(_has_embedding_credentials())
                    self.assertEqual(os.environ["EMBEDDING_API_KEY"], "embed-key")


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
