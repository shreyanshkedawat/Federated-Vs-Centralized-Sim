import os
import argparse
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from torchvision.datasets import CIFAR10


CLASS_NAMES = ["cat", "deer", "dog", "frog", "horse"]  # order we will expose externally
# CIFAR-10 original class index mapping
_CIFAR10_LABELS = {
	0: "airplane", 1: "automobile", 2: "bird", 3: "cat", 4: "deer",
	5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck"
}
TARGET_LABEL_INDICES = [3, 4, 5, 6, 7]  # cat,deer,dog,frog,horse


class CIFAR5Subset(Dataset):
	"""Subset of CIFAR-10 containing only specified five classes.

	Provides remapped labels 0..4 in the order: cat,deer,dog,frog,horse
	"""
	def __init__(self, root: str, train: bool, transform=None, download: bool = True):
		self.transform = transform
		self.base = CIFAR10(root=root, train=train, transform=None, download=download)
		self.indices: List[int] = []
		self.remapped_labels: List[int] = []
		label_to_new = {orig: i for i, orig in enumerate(TARGET_LABEL_INDICES)}
		for idx, (_, lbl) in enumerate(self.base):
			if lbl in TARGET_LABEL_INDICES:
				self.indices.append(idx)
				self.remapped_labels.append(label_to_new[lbl])

	def __len__(self):
		return len(self.indices)

	def __getitem__(self, i: int):
		img, _ = self.base[self.indices[i]]
		lbl = self.remapped_labels[i]
		if self.transform:
			img = self.transform(img)
		return img, lbl


def get_device() -> torch.device:
	if torch.backends.mps.is_available():
		return torch.device("mps")
	if torch.cuda.is_available():
		return torch.device("cuda")
	return torch.device("cpu")


def build_dataloaders(data_dir: str, batch_size: int, num_workers: int = 2) -> Tuple[DataLoader, DataLoader]:
	train_tf = transforms.Compose([
		transforms.RandomHorizontalFlip(),
		transforms.RandomCrop(32, padding=4),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
	])
	test_tf = transforms.Compose([
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
	])
	train_ds = CIFAR5Subset(root=data_dir, train=True, transform=train_tf, download=True)
	test_ds = CIFAR5Subset(root=data_dir, train=False, transform=test_tf, download=True)
	train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False)
	test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
	return train_loader, test_loader


def build_model(pretrained: bool, device: torch.device) -> nn.Module:
	# Use torchvision ResNet18
	if pretrained:
		try:
			weights = torchvision.models.ResNet18_Weights.DEFAULT
			model = torchvision.models.resnet18(weights=weights)
		except Exception:
			model = torchvision.models.resnet18(weights=None)
	else:
		model = torchvision.models.resnet18(weights=None)
	# Replace final FC layer for 5 classes
	in_features = model.fc.in_features
	model.fc = nn.Linear(in_features, len(TARGET_LABEL_INDICES))
	return model.to(device)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
	model.eval()
	correct = 0
	total = 0
	loss_sum = 0.0
	criterion = nn.CrossEntropyLoss()
	with torch.no_grad():
		for imgs, labels in loader:
			imgs = imgs.to(device)
			labels = labels.to(device)
			outputs = model(imgs)
			loss = criterion(outputs, labels)
			loss_sum += loss.item() * labels.size(0)
			preds = outputs.argmax(1)
			correct += (preds == labels).sum().item()
			total += labels.size(0)
	return correct / total, loss_sum / total


def train(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader, device: torch.device,
		  epochs: int, lr: float, weight_decay: float, out_dir: str):
	criterion = nn.CrossEntropyLoss()
	optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
	scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

	best_acc = 0.0
	os.makedirs(out_dir, exist_ok=True)

	for epoch in range(1, epochs + 1):
		model.train()
		running_loss = 0.0
		correct = 0
		total = 0
		for imgs, labels in train_loader:
			imgs = imgs.to(device)
			labels = labels.to(device)
			optimizer.zero_grad()
			outputs = model(imgs)
			loss = criterion(outputs, labels)
			loss.backward()
			optimizer.step()
			running_loss += loss.item() * labels.size(0)
			preds = outputs.argmax(1)
			correct += (preds == labels).sum().item()
			total += labels.size(0)
		scheduler.step()
		train_acc = correct / total
		train_loss = running_loss / total
		test_acc, test_loss = evaluate(model, test_loader, device)
		print(f"Epoch {epoch:03d}/{epochs} | Train Acc {train_acc:.4f} Loss {train_loss:.4f} | Test Acc {test_acc:.4f} Loss {test_loss:.4f}")
		if test_acc > best_acc:
			best_acc = test_acc
			torch.save({
				'epoch': epoch,
				'model_state': model.state_dict(),
				'best_acc': best_acc,
				'optimizer_state': optimizer.state_dict(),
				'scheduler_state': scheduler.state_dict(),
				'class_names': CLASS_NAMES
			}, os.path.join(out_dir, 'best_cifar5_resnet18.pt'))
			print(f"  Saved new best model (accuracy={best_acc:.4f})")

	print(f"Training complete. Best test accuracy: {best_acc:.4f}")


def parse_args():
	p = argparse.ArgumentParser(description="Train ResNet18 on CIFAR-10 5-class subset (cat,deer,dog,frog,horse)")
	p.add_argument('--data-dir', type=str, default='./data', help='CIFAR-10 root directory')
	p.add_argument('--batch-size', type=int, default=128)
	p.add_argument('--epochs', type=int, default=30)
	p.add_argument('--lr', type=float, default=1e-3)
	p.add_argument('--weight-decay', type=float, default=1e-4)
	p.add_argument('--pretrained', action='store_true', help='Use ImageNet pretrained ResNet18 weights')
	p.add_argument('--out-dir', type=str, default='artifacts')
	return p.parse_args()


def main():
	args = parse_args()
	device = get_device()
	print(f"Using device: {device}")
	train_loader, test_loader = build_dataloaders(args.data_dir, args.batch_size)
	model = build_model(args.pretrained, device)
	train(model, train_loader, test_loader, device, args.epochs, args.lr, args.weight_decay, args.out_dir)


if __name__ == '__main__':
	main()
