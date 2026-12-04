import torch
from torch.utils.data import DataLoader, IterableDataset


class SequencePackingIterableDataset(IterableDataset):
    """Stream text rows into fixed-length causal-LM token blocks."""

    def __init__(
        self,
        rows,
        tokenizer,
        sequence_length: int,
        text_field: str = "text",
        add_eos: bool = True,
    ) -> None:
        super().__init__()
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self.rows = rows
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.text_field = text_field
        self.add_eos = add_eos

    def __iter__(self):
        buffer: list[int] = []
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        for row in self.rows:
            text = (
                row.get(self.text_field, "")
                if isinstance(row, dict)
                else getattr(row, self.text_field, "")
            )
            if not text:
                continue
            encoded = self.tokenizer(text, add_special_tokens=False)
            token_ids = list(encoded["input_ids"])
            if self.add_eos and eos_token_id is not None:
                token_ids.append(int(eos_token_id))
            buffer.extend(int(token_id) for token_id in token_ids)
            while len(buffer) >= self.sequence_length:
                chunk = buffer[: self.sequence_length]
                del buffer[: self.sequence_length]
                input_ids = torch.tensor(chunk, dtype=torch.long)
                yield {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones_like(input_ids),
                    "labels": input_ids,
                }


def build_fineweb_dataloader(
    tokenizer,
    sequence_length: int,
    batch_size: int,
    *,
    dataset_name: str = "HuggingFaceFW/fineweb",
    dataset_config: str = "sample-10BT",
    split: str = "train",
    num_workers: int = 0,
    rank: int = 0,
    world_size: int = 1,
    drop_last: bool = False,
):
    from datasets import load_dataset
    from datasets.distributed import split_dataset_by_node

    rows = load_dataset(dataset_name, name=dataset_config, split=split, streaming=True)
    if world_size > 1:
        rows = split_dataset_by_node(rows, rank=rank, world_size=world_size)
    dataset = SequencePackingIterableDataset(rows, tokenizer=tokenizer, sequence_length=sequence_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=drop_last,
    )


def repeat_batches(dataloader):
    while True:
        iterator = iter(dataloader)
        first = next(iterator, None)
        if first is None:
            raise ValueError("FineWeb yielded no complete training batch")
        yield first
        yield from iterator
