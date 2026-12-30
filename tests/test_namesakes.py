import numpy as np

from namesakes import agent, baselines, dataset, metrics, wikipedia


def test_b_cubed_on_known_cases():
    truth = ["a", "a", "b", "b"]
    assert metrics.b_cubed(truth, [0, 0, 1, 1]) == (1, 1, 1)
    assert metrics.b_cubed(truth, [0, 0, 0, 0])[:2] == (0.5, 1)
    assert metrics.b_cubed(truth, [0, 1, 2, 3])[:2] == (1, 0.5)
    assert metrics.is_perfect(truth, [5, 5, 2, 2])
    assert not metrics.is_perfect(truth, [0, 0, 0, 1])


def test_biography_needs_both_years_in_the_first_lines():
    text = "Ann Lee (1 May 1800 – 2 June 1870) was a painter."
    assert wikipedia.biography({"title": "Ann Lee (painter)", "text": text})["died"] == 1870
    assert wikipedia.biography({"title": "Ann Lee", "text": "Ann Lee (born 1990) is a painter."}) is None
    father = "Ann Lee (1 May 18002 June 1870) was a painter.\n\nHer father was Tom Lee (1770–1830)."
    assert wikipedia.biography({"title": "Ann Lee", "text": father}) is None


def test_snippets_drop_life_dates_and_reference_sections():
    body = "Lee painted the harbour of the town many times and sold the pictures to visitors. " * 5
    text = f"Ann Lee (1800 – 1870) was a painter. {body}\n\nReferences\n{body.replace('harbour', 'SOURCE')}"
    parts = dataset.snippets(text)
    assert parts and not any("1870" in p or "SOURCE" in p for p in parts)


def test_name_is_masked():
    assert baselines.mask_name("Ann Lee was born. Lee moved.", "Ann Lee") == "[MASK] was born. [MASK] moved."


class FakeModel:
    """Says SAME when both folders mention the same colour, and counts its calls."""
    calls = 0

    def ask(self, system, user, max_tokens):
        self.calls += 1
        a, b = user.split("Folder B")
        same = any(c in a and c in b for c in ("red", "blue"))
        return f"Reason: colours\nVerdict: {'SAME' if same else 'DIFFERENT'}"


def case(*texts):
    return {"name": "Ann Lee", "snippets": [{"text": t, "person": t} for t in texts]}


def test_agent_merges_split_folders_and_never_repeats_a_question():
    model = FakeModel()
    folders, log = agent.run_agent(model, case("red", "red", "blue"), np.full((3, 3), 0.8), [0, 1, 2], 0.7, 0.7)
    assert folders[0] == folders[1] != folders[2]
    asked = [(tuple(e["a"]), tuple(e["b"])) for e in log]
    assert len(asked) == len(set(asked)) == model.calls


def test_agent_splits_only_when_similarity_and_model_agree():
    texts, draft = case("red", "blue"), [0, 0]
    unlike, alike = np.array([[1, .5], [.5, 1]]), np.array([[1, .9], [.9, 1]])
    assert len(set(agent.run_agent(FakeModel(), texts, unlike, draft, 0.7, 0.7)[0])) == 2
    model = FakeModel()
    assert agent.run_agent(model, texts, alike, draft, 0.7, 0.7)[0] == [0, 0] and model.calls == 0


def test_single_prompt_keeps_forgotten_texts():
    class Model:
        def ask(self, *_, **__):
            return "Painter, born 1800: 1, 3"
    folders, _ = agent.run_single_prompt(Model(), case("x", "y", "z"))
    assert folders[0] == folders[2] != folders[1]
