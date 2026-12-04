"""wall-x-love-mcore: training wall-oss-0.5 on Megatron-Core primitives.

The import name stays `wall_mcore` (it is what the paper cites).  The modules are laid out like the training
layer of Megatron-LM (`megatron.training`):

    arguments.py   command-line arguments shared by the training and the benchmark CLI
    initialize.py  process group + Megatron-Core parallel state
    data.py        recipe loading, the data pipeline, collated batch -> packed (THD) model inputs
    model.py       model_provider(): the MegatronModule and its TransformerConfigs
    converter.py   load_checkpoint(): upstream weights -> this model's parameter layout
    training.py    get_model / get_optimizer / forward_step / loss_func / train_step, and the Trainer
    train.py       `python -m wall_mcore.train`
    bench.py       `python -m wall_mcore.bench` (the step-time benchmark behind the paper's numbers)
    harness.py     the measurement protocol used by bench.py
"""

__version__ = "1.0.0"
