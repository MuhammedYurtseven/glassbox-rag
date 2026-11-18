Week 3 - Alignment: Instruction Tuning, RLHF and DPO

A pretrained model continues text; it does not reliably follow instructions. Alignment turns it into a helpful assistant.

Supervised fine-tuning (SFT): the model is fine-tuned on demonstrations, that is, prompts paired with high-quality responses written by people.

RLHF, as used for InstructGPT (Ouyang et al., 2022), has three steps:
1. Supervised fine-tuning on demonstrations.
2. Training a reward model on human comparisons: labelers rank several responses to the same prompt.
3. Optimizing the model against the reward model with reinforcement learning, usually PPO. A KL penalty keeps the model close to the SFT model so that it does not exploit weaknesses of the reward model.

A notable InstructGPT result: labelers preferred the outputs of the 1.3B-parameter InstructGPT model over those of the 175B-parameter GPT-3, even though it has over 100 times fewer parameters.

DPO (Direct Preference Optimization, Rafailov et al., 2023) removes the separate reward model and the reinforcement learning loop. It shows that the RLHF objective can be optimized with a simple classification-style loss directly on preference pairs, a chosen and a rejected response, which makes training simpler and more stable.

Risks:
- Reward hacking: the model finds outputs that score well with the reward model but are not actually better.
- Sycophancy: the model tells users what they want to hear instead of what is true.
