"""Cross-server guard: no two servers may share an enum member *set* while
advertising it in a different order (issue #97).

CPython compares and hashes ``Literal[...]`` by the **frozenset** of its args,
so pydantic's core-schema cache conflates two Literals with the same members:
whichever model builds its JSON schema first supplies the enum order for *all*
of them, and ``/capabilities`` then depends on which module happened to be
imported first.  ``canonical_language_codes()`` has pinned the *language* enums
against exactly this (the Ming pair shipped it once: the MoE snapshot carried
the 0.5b server's code order), and
``test_language_contract.test_capabilities_languageEnum_advertisedInCanonicalSortedOrder``
checks each server against the sorted order on its own.

Issue #97 found the trap from the other side, in a field no language test looks
at: VelvetVoice and Pocket TTS both advertise the engine's 27 character voices,
and with the rest of the fleet loaded VelvetVoice's advertised order silently
became Pocket TTS's declaration order.  Two module imports never reproduce it —
the cache only conflates once enough schemas are in flight — which is why this
needs a fleet-sized guard rather than fifteen per-server ones.

What is asserted, once for the fleet rather than once per server:

* every enum a server advertises at ``/capabilities`` is grouped by its member
  *set*, and each set shared by more than one server is shared in exactly one
  order;
* the registry below still covers every ``impl/server_*.py``, so a new engine
  cannot slip past this check unnoticed.

A clash is fixed either by declaring the same order in both servers (what
Pocket TTS and VelvetVoice do — both sort) or by not building a ``Literal`` at
all (what VelvetVoice's ``voice`` field used to do: the names were read from the
loaded bundle, validated at request time, and never advertised as an enum).
Which is worth doing is the interesting question — an enum the server cannot
derive from its own package is a list that can drift from the checkpoint.
"""

import pytest
from fastapi.testclient import TestClient
from helpers import assertRegistryCoversEveryServerScript

import server_audio8TTS
import server_breezeBlue
import server_chatterbox
import server_dotsTTS
import server_fasterQwen3TTS
import server_indexTTS
import server_kittenTTS
import server_luxTTS
import server_ming3TTS
import server_ming3TTS_moe
import server_omnivoice
import server_pocketTTS
import server_qwen3TTS
import server_qwen3TTS_mlx
import server_velvetVoice
import server_voxcpm

SERVER_MODULES = [
    server_chatterbox,
    server_omnivoice,
    server_qwen3TTS,
    server_qwen3TTS_mlx,
    server_fasterQwen3TTS,
    server_dotsTTS,
    server_indexTTS,
    server_luxTTS,
    server_ming3TTS,
    server_ming3TTS_moe,
    server_voxcpm,
    server_breezeBlue,
    server_pocketTTS,
    server_audio8TTS,
    server_kittenTTS,
    server_velvetVoice,
]


@pytest.fixture(scope="module")
def advertisedEnumsByServer():
    """``{server module name: {parameter name: enum tuple}}`` for the fleet.

    Read from ``/capabilities`` rather than from the model classes, because the
    document is the thing the collision corrupts -- and because it is derived
    from the request models, this cannot drift away from what a server actually
    enforces (design decision D4).
    """
    enums = {}
    for module in SERVER_MODULES:
        # No context manager: entering it would run the lifespan and load a
        # (stubbed) model.
        document = TestClient(module.app).get("/capabilities").json()
        enums[module.__name__] = {
            parameter["name"]: tuple(parameter["enum"])
            for parameter in document["parameters"]
            if parameter.get("enum")
        }
    return enums


def _ownersByMemberSet(advertisedEnumsByServer):
    """Every advertised enum, keyed by the frozenset pydantic would cache it under."""
    owners = {}
    for server, enums in advertisedEnumsByServer.items():
        for parameter, members in enums.items():
            owners.setdefault(frozenset(members), []).append((server, parameter, members))
    return owners


def test_sharedEnumMemberSets_areAllAdvertisedInOneOrder(advertisedEnumsByServer):
    # GIVEN every enum the fleet advertises, grouped by member set,
    # WHEN more than one server shares a set, THEN they must agree on its
    # order -- or pydantic's core-schema cache lets module import order decide
    # what one of them advertises.
    clashes = []
    for members, owners in _ownersByMemberSet(advertisedEnumsByServer).items():
        orders = {owner[2] for owner in owners}
        if len(orders) > 1:
            clashes.append(
                f"  {len(members)}-member set {sorted(members)[:4]}... shared by "
                + "; ".join(
                    f"{server}.{parameter} = {list(declared)[:4]}..."
                    for server, parameter, declared in owners
                )
            )
    assert not clashes, (
        "these servers advertise the same enum member set in different "
        "orders, so a pydantic Literal-cache collision can reorder one of "
        "them's /capabilities enums depending on import order:\n"
        + "\n".join(clashes)
        + "\nEither declare one order in both (sorted, as "
        "canonical_language_codes() does for languages) or drop the Literal in "
        "favour of a value validated at request time."
    )


def test_registeredServersCoverEveryImplServerScript():
    assertRegistryCoversEveryServerScript(SERVER_MODULES)
