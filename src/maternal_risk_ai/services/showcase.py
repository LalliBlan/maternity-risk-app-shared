"""Curated existing synthetic visits for a five-pregnancy demonstration.

No predictions or evidence are generated here. Actual gestational ages are read
from the repository; the middle visits are around 32 weeks, not exactly 31.
"""
from maternal_risk_ai.data_access.repository import RepositoryError

SHOWCASE_PREGNANCIES = ('PG00001', 'PG00002', 'PG00003', 'PG00007', 'PG00008')
SHOWCASE_STAGES = ('V05', 'V07', 'V10')


def showcase_visits(repository):
    visits = []
    for pregnancy_id in SHOWCASE_PREGNANCIES:
        available = {v.visit_id: v for v in repository.list_visits(pregnancy_id) if v.runs}
        for stage in SHOWCASE_STAGES:
            identifier = f'{pregnancy_id}_{stage}'
            if identifier not in available:
                raise RepositoryError('A configured showcase visit is unavailable')
            visits.append(available[identifier])
    return tuple(visits)
