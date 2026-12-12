// Retrain 3: Retrain 2's schedule (10k steps, 32 x 2 accumulation = 64 per update) on the original reverse split
// (mc_tr20_ts40: train and validation lengths 2-20, test lengths 21-40, so the test set is truly OOD).
// eval_steps stays final.jsonnet's 2000, so checkpoints land at 2000, 4000, ..., 10000.
{
    trainer+: {
        max_steps: 10000,
        target_batch_size: 32,
        gradient_accumulation_steps: 2,
    },
}
