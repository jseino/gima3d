"""GIMA-3D の論文入力に対する数値条件と、現在の実行識別情報。"""

MATRIX_SHAPE = (10000, 2756)
PAPER_SCHEMA_HASH = "137bab6f313e623d199863fba999d64081a2e5ae0e5c7e9d2d642a2d2528914b"
PAPER_MATRIX_SHA256 = "c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d"
DATASET_HASH = "f0d52c92e887dd275c2519f3f3b0e1ff0c2de55777d648e06fb45f8a6d3e160f"
TARGETS_HASH = "5143bb2210868f9efdad0309edea5648f83563dad29b7105b04410b839bc8b13"
HISTORICAL_MOLECULES_SHA256 = "0734c9f861f92cef9db229a730c878fabd28c279c7fd5222f3b42f7e53ce30d0"
N_VALIDATION_CHECKS = 900051
GROUP_COUNTS = {"base_even": 1400, "global": 45, "fixed_polarity": 36,
                "bond_polarity": 193, "graph3d": 171, "angles": 220,
                "polar_joint3": 260, "torsion_even_odd": 420, "gasteiger": 11}
CORE_VERSIONS = {"numpy": "2.3.5", "networkx": "3.7", "rdkit": "2026.09.2"}


def expected_source_results():
    """実際のソース・Python版を含む現行protocolに数値条件を結び付ける。"""
    from gima3d_fixed.pipeline import protocol_identity
    from gima3d_fixed.common_input import digest
    return {"protocol_hash": digest(protocol_identity("paper")),
            "schema_hash": PAPER_SCHEMA_HASH, "dataset_hash": DATASET_HASH,
            "feature_matrix_sha256": PAPER_MATRIX_SHA256}
