import json
from collections import Counter
from pathlib import Path

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "eval" / "golden_queries.json"

REQUIRED_FIELDS = {
    "id",
    "category",
    "difficulty",
    "question",
    "expected_pages",
    "ground_truth",
    "answerable",
}
ALLOWED_CATEGORIES = {
    "simple",
    "stat_table",
    "recipe",
    "multi_hop",
    "alias",
    "guide",
    "version",
    "unanswerable",
    "paraphrase",
    "compare_table",
    "recipe_chain",
    "false_premise",
    "out_of_scope",
    "near_duplicate",
}
UNANSWERABLE_CATEGORIES = {"unanswerable", "false_premise", "out_of_scope"}
FORBIDDEN_PAGE_PREFIXES = (
    "Legacy:",
    "File:",
    "Category:",
    "Template:",
    "Special:",
    "Module:",
    "MediaWiki:",
)


def load_golden():
    with GOLDEN_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def test_golden_set_is_complete_and_ordered():
    queries = load_golden()
    assert len(queries) == 40
    assert [query["id"] for query in queries] == [
        f"q{index:02d}" for index in range(1, 41)
    ]


def test_golden_entries_have_required_fields():
    for query in load_golden():
        missing = REQUIRED_FIELDS - query.keys()
        assert not missing, f"{query.get('id')} is missing {missing}"

        assert isinstance(query["id"], str) and query["id"]
        assert isinstance(query["category"], str) and query["category"]
        assert isinstance(query["difficulty"], str) and query["difficulty"]
        assert isinstance(query["question"], str) and query["question"].strip()
        assert isinstance(query["ground_truth"], str)
        assert query["ground_truth"].strip()
        assert isinstance(query["answerable"], bool)

        pages = query["expected_pages"]
        assert isinstance(pages, list)
        assert all(isinstance(page, str) and page.strip() for page in pages)
        assert len(pages) == len(set(pages))

        if "notes" in query:
            assert isinstance(query["notes"], str)
            assert query["notes"].strip()


def test_difficulty_split_matches_documented_tiers():
    queries = load_golden()
    counts = Counter(query["difficulty"] for query in queries)
    assert counts == {"easy": 25, "hard": 15}
    assert all(query["difficulty"] == "easy" for query in queries[:25])
    assert all(query["difficulty"] == "hard" for query in queries[25:])


def test_categories_and_answerability_are_consistent():
    for query in load_golden():
        assert query["category"] in ALLOWED_CATEGORIES

        expected_answerable = query["category"] not in UNANSWERABLE_CATEGORIES
        assert query["answerable"] is expected_answerable, query["id"]

        if query["answerable"]:
            assert query["expected_pages"], query["id"]
        if query["category"] == "out_of_scope":
            assert query["expected_pages"] == [], query["id"]


def test_expected_pages_stay_in_corpus_scope():
    for query in load_golden():
        for page in query["expected_pages"]:
            assert not page.startswith(FORBIDDEN_PAGE_PREFIXES), (
                f"{query['id']} expects out-of-scope page {page!r}"
            )


def test_questions_are_unique():
    questions = [" ".join(query["question"].casefold().split()) for query in load_golden()]
    assert len(questions) == len(set(questions))
