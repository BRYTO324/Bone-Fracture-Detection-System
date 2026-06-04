import torch
from pathlib import Path

class DummyFractureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = torch.nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2)
        self.pool = torch.nn.AdaptiveAvgPool2d((7, 7))
        self.fc = torch.nn.Linear(32 * 7 * 7, 2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def main():
    model = DummyFractureModel()
    model.eval()
    model_dir = Path(__file__).resolve().parent / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    trace_input = torch.randn(1, 3, 224, 224)
    scripted = torch.jit.trace(model, trace_input)
    model_path = model_dir / 'model.pt'
    scripted.save(model_path)
    print(f'Saved dummy model to {model_path}')


if __name__ == '__main__':
    main()
