"""Nomes das comunidades a partir dos filmes-âncora do config."""
from config import COMMUNITY_ANCHORS, SUBCOMMUNITY_ANCHORS


def communityNames(nodes):
    names = {}
    for movieId, name in COMMUNITY_ANCHORS.items():
        row = nodes[nodes.movieId == movieId]
        assert len(row) == 1, f"filme-âncora {movieId} ({name}) não está na rede"
        comm = int(row.community.iloc[0])
        assert comm not in names, f"duas âncoras na comunidade C{comm}: '{names[comm]}' e '{name}'"
        names[comm] = name
    return names


def subcommunityNames(nodes):
    names = {}
    for movieId, name in SUBCOMMUNITY_ANCHORS.items():
        row = nodes[nodes.movieId == movieId]
        assert len(row) == 1, f"filme-âncora {movieId} ({name}) não está na rede"
        sub = str(row.subcommunity.iloc[0])
        assert "." in sub and "resíduo" not in sub, f"âncora {movieId} ({name}) caiu em '{sub}'"
        assert sub not in names, f"duas âncoras na subcomunidade {sub}: '{names[sub]}' e '{name}'"
        names[sub] = name
    return names


def communityLabel(comm, names, short=False):
    comm = int(comm)
    if short or comm not in names:
        return f"C{comm}"
    return f"C{comm}: {names[comm]}"


def subcommunityLabel(sub, names, short=False):
    if short or sub not in names:
        return sub
    return f"{sub}: {names[sub]}"
