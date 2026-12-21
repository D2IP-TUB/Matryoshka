"""Restricting an overlap query to the first table indices of the index.

A larger lake can be appended to an existing index table (web_tables_100k after
web_tables), its tables after the existing ones. ``max_table_index`` lets a run
on the smaller lake search only its own tables, without a second index. The
tests pin the SQL filter and the argument check.
"""
import polars as pl
import pytest

from matryoshka import retrieval
from matryoshka.retrieval import JoinDiscovery


def make_discovery(monkeypatch, max_table_index):
    instance = JoinDiscovery.__new__(JoinDiscovery)
    instance.conninfo = 'postgresql://user:pw@localhost:5432/beluga'
    instance.index_col_name = 'index'
    instance.max_table_index = max_table_index
    instance.overlap_query = (
        "SELECT key FROM t WHERE key IN ('joint_distinct_tokens' ) exclusion_clause LIMIT top_k"
    )
    queries = []
    monkeypatch.setattr(retrieval.pl, 'read_database_uri', lambda query, conninfo: queries.append(query) or pl.DataFrame())
    return instance, queries


QUERY = pl.DataFrame({'index': [0, 1], 'key': ['a', 'b']})


def test_no_limit_leaves_the_query_unfiltered(monkeypatch):
    discovery, queries = make_discovery(monkeypatch, None)
    discovery._run_overlap_query(QUERY, 5)
    assert 'table_index <=' not in queries[0]


def test_limit_filters_the_table_index(monkeypatch):
    discovery, queries = make_discovery(monkeypatch, 4677)
    discovery._run_overlap_query(QUERY, 5)
    assert 'AND table_index <= 4677' in queries[0]


def test_limit_combines_with_excluded_tables(monkeypatch):
    discovery, queries = make_discovery(monkeypatch, 3332)
    discovery._run_overlap_query(QUERY, 5, exclude_table_indices=[7, 9])
    assert 'AND table_index NOT IN (7,9) AND table_index <= 3332' in queries[0]


@pytest.mark.parametrize('value', [-1, 1.5, True, '10'])
def test_invalid_limits_are_rejected(value):
    with pytest.raises(ValueError):
        JoinDiscovery('t', 't_overlap', max_table_index=value)
