"""Single source of truth for the baseline matrix's hyper-parameters.

The training launcher and the scoring backend both read this table, so a checkpoint can
never be scored under a different architecture than it was trained with. The backend
loads state dicts with ``strict=True``, which turns any drift between the two into an
immediate error instead of a silent mismatch.

Provenance of each setting
--------------------------
``CRAFT`` / ``CRAFT-R``
    ``D:/R/CRAFT/README.md`` gives the command verbatim for mooc and states the two
    dataset-independent choices: ``--embedding_size 64`` for the small datasets, which
    lists both mooc and uci, and ``--num_output_layer 2`` "for all experiments". CRAFT-R
    is defined there as the same command plus ``--output_cat_repeat_times``. The repo's
    ``--load_best_configs`` table has no CRAFT branch at all, so these flags have to be
    passed explicitly. ``--batch_size 200`` and ``--num_neighbors 30`` are the example
    command's values; the paper's Table 6 lists per-dataset values that are not in the
    repo, so for uci these two are the example's and not confirmed against Table 6
    [verify].

``DyGFormer``
    ``--load_best_configs``, which is the authors' own per-dataset table
    (``utils/load_configs.py``): uci falls to the default branch,
    ``max_input_sequence_length=32``, ``patch_size=1``, ``dropout=0.1``,
    ``num_layers=2``; mooc gets ``max_input_sequence_length=256``, ``patch_size=8``,
    ``dropout=0.1``. Nothing is hand-tuned here.

Why ``--version``
-----------------
``save_model_name`` is built from model name, seed, batch size, neighbours, dropout and
layer count -- none of which differ between CRAFT and CRAFT-R, whose only difference is
one boolean flag. Without a distinct ``--version`` the two variants would write to the
same checkpoint path and silently overwrite each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DATASETS = ("uci", "mooc")
SEEDS = (0, 1, 2, 3, 4)

# README: the mooc example command, minus the run-control flags.
_CRAFT_BASE = [
    "--batch_size",
    "200",
    "--num_neighbors",
    "30",
    "--embedding_size",
    "64",
    "--loss",
    "BPR",
    "--hidden_dropout",
    "0.1",
    "--attn_dropout_prob",
    "0.1",
    "--emb_dropout_prob",
    "0.1",
    "--shuffle",
    "--output_cat_time_intervals",
    "--num_output_layer",
    "2",
    "--num_layers",
    "2",
    "--use_pos",
]


@dataclass(frozen=True)
class Variant:
    """One row of the baseline matrix."""

    name: str
    model_name: str
    version: str
    flags: list[str] = field(default_factory=list)
    note: str = ""

    def arch_flags(self) -> list[str]:
        """Flags the scorer must repeat to rebuild the same architecture."""
        return list(self.flags)


VARIANTS: dict[str, Variant] = {
    "CRAFT": Variant(
        name="CRAFT",
        model_name="CRAFT",
        version="craft",
        flags=list(_CRAFT_BASE),
        note="README command without --output_cat_repeat_times",
    ),
    "CRAFT-R": Variant(
        name="CRAFT-R",
        model_name="CRAFT",
        version="craftr",
        flags=[*_CRAFT_BASE, "--output_cat_repeat_times"],
        note="README: CRAFT-R is CRAFT plus --output_cat_repeat_times",
    ),
    "DyGFormer": Variant(
        name="DyGFormer",
        model_name="DyGFormer",
        version="dygformer",
        flags=["--load_best_configs"],
        note="authors' own per-dataset best-config table",
    ),
}


def save_model_name(
    variant: Variant,
    seed: int,
    args_batch_size: str,
    num_neighbors: str,
    dropout: str,
    num_layers: str,
) -> str:
    """Reproduce ``train_link_prediction.py``'s per-run checkpoint name."""
    return (
        f"{variant.model_name}_seed{seed}_batchsize{args_batch_size}"
        f"_num_neighbors{num_neighbors}_dropout{dropout}"
        f"_numlayers{num_layers}_v{variant.version}"
    )


def train_argv(
    variant: Variant,
    dataset: str,
    seed: int,
    gpu: int,
    num_epochs: int,
    patience: int,
    val_select_frac: float = 0.5,
    learning_rate: float | None = None,
) -> list[str]:
    """Full argv for one training run, with the two leakage gates always on."""
    argv = [
        "--dataset_name",
        dataset,
        "--model_name",
        variant.model_name,
        "--seed",
        str(seed),
        "--gpu",
        str(gpu),
        "--num_runs",
        "1",
        "--num_epochs",
        str(num_epochs),
        "--patience",
        str(patience),
        "--version",
        variant.version,
        # leakage gates: selection sees only validation-A, test is never evaluated
        "--val_select_frac",
        str(val_select_frac),
        "--skip_test",
        *variant.flags,
    ]
    if learning_rate is not None:
        argv += ["--learning_rate", str(learning_rate)]
    return argv


def score_extra_args(variant: Variant) -> list[str]:
    """Flags the backend passes to CRAFT's parser so the architecture matches."""
    return [*variant.arch_flags(), "--version", variant.version]
