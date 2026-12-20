# SPDX-License-Identifier: MIT
"""Questions answered on scenarios: the registry, ``ask``, the answers, the catalogue and the registered predictions.

Importing the package registers the built-in questions (:mod:`.ensemble_cutoff`: ``ensemble_cutoff``; :mod:`.harmonic_state`: ``harmonic_statistics``, ``harmonic_squeezing``, ``harmonic_entanglement``,
``conditioned_harmonic_state``; :mod:`.directions`: one or two for each of the other research directions; :mod:`.catalogue`: ``photoelectron_spectrum``, ``electron_number_statistics``, ``solid_harmonic_yield``,
``harmonic_modes``, ``certification_budget``) and the routes they run (:class:`QuestionRoute`, whose validity every answer carries).
Predictions are registered with :func:`register_prediction` (an answer of :func:`ask` on its scenario) and scored with
:func:`score_prediction` (:mod:`ultrafastq.benchmarks.predictions`).
"""
from ..benchmarks.predictions import Measurement, score_prediction
from . import (  # noqa: F401  (registers the built-in questions)
    catalogue,
    directions,
    ensemble_cutoff,
    harmonic_state,
)
from .core import (
    DIRECTIONS,
    Answer,
    Question,
    QuestionNotApplicable,
    QuestionRoute,
    Requirement,
    ask,
    catalogue_markdown,
    evidence_of,
    explain,
    get_question,
    get_question_route,
    intensity_law_modes,
    list_question_routes,
    list_questions,
    prediction_counts,
    register_prediction,
    register_question,
    register_question_route,
    route_validity,
)

__all__ = ["Question", "Answer", "Requirement", "QuestionNotApplicable", "register_question", "get_question", "list_questions",
           "evidence_of", "ask", "explain", "catalogue_markdown", "DIRECTIONS", "register_prediction", "score_prediction", "Measurement",
           "prediction_counts", "QuestionRoute", "register_question_route", "get_question_route", "list_question_routes",
           "route_validity", "intensity_law_modes"]
