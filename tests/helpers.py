from speakability_eval.metrics.base import Context, Turn
from speakability_eval.metrics.builtin.markup import MarkupMetric
from speakability_eval.metrics.builtin.rich_elements import RichElementsMetric
from speakability_eval.metrics.builtin.structure import StructureMetric
from speakability_eval.metrics.builtin.urls_and_codes import UrlsAndCodesMetric
from speakability_eval.metrics.builtin.visual_references import VisualReferencesMetric

METRICS = {
    m.id: m
    for m in (
        MarkupMetric(),
        UrlsAndCodesMetric(),
        StructureMetric(),
        VisualReferencesMetric(),
        RichElementsMetric(),
    )
}


def make_turn(text, user_text="", elements=()):
    return Turn("c", 0, text, user_text=user_text, elements=tuple(elements))


def run(metric_id, text, user_text="", elements=()):
    turn = make_turn(text, user_text, elements)
    result = METRICS[metric_id].score(turn, Context(turns=(turn,)))
    for s in result.evidence:  # offsets must index the turn text exactly
        assert text[s.start : s.end] == s.text
    return result


def evidence_texts(result):
    return [s.text for s in result.evidence]
