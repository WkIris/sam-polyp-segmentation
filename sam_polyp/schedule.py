import random


def epoch_order(samples, *, seed: int, epoch: int):
    order = list(samples)
    random.Random(f"sam-polyp:order:{seed}:{epoch}").shuffle(order)
    return order


def better_checkpoint(score: float, best: float | None) -> bool:
    return best is None or score > best
