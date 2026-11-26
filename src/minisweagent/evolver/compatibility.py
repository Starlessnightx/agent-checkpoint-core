"""Known lossless checkpoint migrations for the Evolver runner."""

# The new runtime adds a disabled-by-default timeout policy. The checkpoint schema,
# message formatter, budgets and model cursor are unchanged across this pair.
TIMEOUT_POLICY_MIGRATION = (
    "64bef11736f41e9d5e6da0ebe9d6d356bfe3ad9d9cf705adae050c886a610aaf",
    "afd814e848c9a614b1adf406df4ca566b956d8d9bd964137bfcbb4a244b9aa02",
)


def lossless_migration(state: dict, current: dict) -> bool:
    old = state["revision"]
    if (old["adapter_sha256"], current["adapter_sha256"]) != TIMEOUT_POLICY_MIGRATION:
        return False
    return (
        state["schema"] == "mini-checkpoint-v1"
        and "timeout_recovery" not in state["config"]["environment"]
        and old | {"adapter_sha256": current["adapter_sha256"]} == current
    )
