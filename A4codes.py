class ImprovedCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),  # Added layer
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Block 4 - Additional depth
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(512 * 8 * 8, 1024),  # Adjusted for new architecture
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


from torchvision import transforms

# For in-domain training
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# For evaluation (no augmentation)
eval_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
# Initialize model
model = ImprovedCNN(num_classes=10).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

# Cosine annealing with warm restarts
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=10, T_mult=2, eta_min=1e-6
)

# Training loop
num_epochs = 50  # Increased epochs
best_in_acc = 0
patience_counter = 0
max_patience = 10

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    total_in_loss = 0
    total_out_loss = 0
    
    out_iter = iter(out_domain_train_loader)
    
    for batch_idx, (imgs_in, labels_in) in enumerate(train_loader):
        imgs_in, labels_in = imgs_in.to(device), labels_in.to(device)
        
        # Get out-domain batch
        try:
            imgs_out, _ = next(out_iter)
            imgs_out = imgs_out.to(device)
        except StopIteration:
            out_iter = iter(out_domain_train_loader)
            imgs_out, _ = next(out_iter)
            imgs_out = imgs_out.to(device)
        
        optimizer.zero_grad()
        
        # In-domain: maximize correct classification
        outputs_in = model(imgs_in)
        loss_in = criterion(outputs_in, labels_in)
        
        # Out-domain: encourage uniform distribution
        outputs_out = model(imgs_out)
        probs_out = F.softmax(outputs_out, dim=1)
        
        # High entropy loss (maximize entropy)
        entropy = -(probs_out * torch.log(probs_out + 1e-10)).sum(dim=1).mean()
        
        # Uniform distribution target
        uniform_target = torch.ones_like(probs_out) / probs_out.size(1)
        kl_loss = F.kl_div(
            torch.log(probs_out + 1e-10), 
            uniform_target, 
            reduction='batchmean'
        )
        
        loss_out = -entropy + 0.5 * kl_loss
        
        # Dynamic weighting - increase out-domain weight as training progresses
        out_weight = 0.05 + 0.15 * min(epoch / 30, 1.0)
        loss = loss_in + out_weight * loss_out
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        total_in_loss += loss_in.item()
        total_out_loss += loss_out.item()
    
    scheduler.step()
    
    avg_loss = total_loss / len(train_loader)
    
    print(
    f"Epoch {epoch+1}/{num_epochs}, "
    f"Total Loss = {avg_loss:.3f}, "
    f"In Loss = {total_in_loss/len(train_loader):.3f}, "
    f"Out Loss = {total_out_loss/len(train_loader):.3f}, "
    f"LR = {optimizer.param_groups[0]['lr']:.6f}"
)

    
    # Evaluate every 3 epochs
    if (epoch + 1) % 3 == 0:
        model.eval()
        with torch.no_grad():
            in_acc = compute_accuracy(eval_in_loader, model)
            out_acc = compute_accuracy(eval_out_loader, model)
        print(f"  -> In-domain: {in_acc:.4f}, Out-domain: {out_acc:.4f}")
        
        # Early stopping based on in-domain performance
        if in_acc > best_in_acc:
            best_in_acc = in_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
        
        if patience_counter >= max_patience:
            print("Early stopping triggered")
            break

# Load best model
model.load_state_dict(torch.load('best_model.pth'))
