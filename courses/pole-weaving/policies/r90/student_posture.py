"""Portable student-policy entry for the official course evaluator."""
import torch


class Policy:
    def __init__(self,checkpoint,device):
        self.device=device
        self.model=torch.jit.load(str(checkpoint),map_location=device).eval()

    def reset(self,seed=None):
        if hasattr(self.model,'reset'):
            self.model.reset(seed)

    @torch.no_grad()
    def act(self,observation):
        history=torch.as_tensor(observation['history'],device=self.device,dtype=torch.float32)
        goal=torch.as_tensor(observation['goal'],device=self.device,dtype=torch.float32)
        if history.shape!=(10,78) or goal.shape!=(570,):
            raise ValueError('Expected 10 x 78 history and 570 goal values')
        return self.model(history[None],goal[None])[0].cpu().numpy()


def load(checkpoint,device='cpu'):
    return Policy(checkpoint,device)
