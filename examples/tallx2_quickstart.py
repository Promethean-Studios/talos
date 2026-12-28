"""Two prompts and a fork on CPU; no checkpoint or network required."""
from contextlib import ExitStack

import torch

from configs.presets import tiny_config
from ddm.tallx2 import Tallx2Pool
from inference import decode_step
from model import TalosGPT


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = TalosGPT(tiny_config().derive()).eval()
    pool = Tallx2Pool(model, block_size=4, prefix_len=5)
    with ExitStack() as cleanup:
        for suffix in (6, 7):
            prompt = torch.tensor([[1, 2, 3, 4, 5, suffix]])
            logits, session = pool.prefill(prompt)
            cleanup.callback(session.release_session)
            tokens = []
            for _ in range(4):
                token = logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(token.item())
                logits = decode_step(model, session, token, session.length)
            print('suffix', suffix, 'greedy', tokens)
        print('prefix block hits:', pool.stats()['block_hits'])
        branch = session.fork()
        cleanup.callback(branch.release_session)
        for cache, choice in ((session, 8), (branch, 9)):
            logits = decode_step(model, cache, torch.tensor([[choice]]), cache.length)
            print('branch', choice, 'next', logits[0, -1].argmax().item())
    print('live blocks after release:', pool.stats()['live_blocks'])


if __name__ == '__main__':
    main()
