from gpt2 import GPT2
from tasks import TEST_LENGTHS, TRAIN_LENGTHS, exact_match, make_examples, single_token_words

N_PER_LENGTH = 5

model = GPT2()
words = single_token_words(model)
print(f"{len(words)} single-token words, e.g. {words[:10]} ... {words[-5:]}")
print(f"example: {make_examples('reverse', words, range(4, 5), 1)[0]}\n")

for task in ("copy", "reverse"):
    for split, lengths in (("train lengths 2-20", TRAIN_LENGTHS), ("test lengths 21-40", TEST_LENGTHS)):
        examples = make_examples(task, words, lengths, N_PER_LENGTH)
        assert all(len(model._encode(ex["target"])) == ex["length"] for ex in examples)
        acc = sum(exact_match(model, ex) for ex in examples) / len(examples)
        print(f"{task:<8}{split:<20}{acc:6.1%}")
