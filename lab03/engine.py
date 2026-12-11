"""单轮训练与评估引擎，支持设备同步计时与超大批量梯度累积。"""
import torch


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def train_one_epoch(model, loader, criterion, optimizer, device,
                    precision="fp32", scaler=None, micro_batch_size=0):
    model.train()
    loss_sum = torch.zeros((), device=device)
    sample_count = 0
    use_amp = precision != "fp32"
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    use_fp16 = precision == "fp16"

    for images, labels in loader:
        if images.device != device:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

        batch_size = images.size(0)
        optimizer.zero_grad(set_to_none=True)
        chunks = (
            [(images, labels)]
            if micro_batch_size <= 0 or batch_size <= micro_batch_size
            else zip(images.split(micro_batch_size), labels.split(micro_batch_size))
        )

        # 无 BatchNorm 时，按样本占比缩放微批损失并累积梯度，等价于完整批量更新。
        for mb_images, mb_labels in chunks:
            mb_size = mb_images.size(0)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(mb_images), mb_labels)
            scaled = loss * (mb_size / batch_size) if mb_size < batch_size else loss
            if use_fp16:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            loss_sum += loss.detach() * mb_size

        if use_fp16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        sample_count += batch_size

    return float(loss_sum.item() / sample_count)


@torch.no_grad()
def evaluate(model, loader, criterion, device, precision="fp32"):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    wrong_count = torch.zeros((), dtype=torch.long, device=device)
    sample_count = 0
    use_amp = precision != "fp32"
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    for images, labels in loader:
        if images.device != device:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        wrong_count += (logits.argmax(dim=1) != labels).sum()
        batch_size = images.size(0)
        loss_sum += loss.detach() * batch_size
        sample_count += batch_size

    return float(loss_sum.item() / sample_count), float(wrong_count.item() / sample_count)
