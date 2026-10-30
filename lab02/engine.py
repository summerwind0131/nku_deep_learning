import torch
from torch import nn

def train_one_epoch(model,loader,criterion,optimizer,device,l2=0.0,
                    precision="fp32",scaler=None):
    model.train()

    data_loss_sum=torch.zeros((), device=device)
    total_loss_sum=torch.zeros((), device=device)
    sample_count=0
    amp_dtype=torch.float16 if precision=="fp16" else torch.bfloat16

    linear_weights=[
        layer.weight for layer in model.modules() if isinstance(layer,nn.Linear)
    ]

    for images,labels in loader:
        images=images.to(device, non_blocking=True)
        labels=labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=precision!="fp32"):
            logits=model(images)
            data_loss=criterion(logits,labels)

        total_loss=data_loss

        if l2>0:
            weight_square_sum=sum(
                weight.square().sum()
                for weight in linear_weights
            )
            total_loss=data_loss+0.5*l2*weight_square_sum
        # FP16 使用跨批次、跨 epoch 保留的 GradScaler；模型参数仍为 FP32。
        if precision=="fp16":
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            optimizer.step()

        batch_size=images.size(0)
        data_loss_sum+=data_loss.detach()*batch_size
        total_loss_sum+=total_loss.detach()*batch_size
        sample_count+=batch_size

    return (
        data_loss_sum.item()/sample_count,
        total_loss_sum.item()/sample_count
    )


def evaluate(model,loader,criterion,device,precision="fp32"):
    model.eval()
    loss_sum=torch.zeros((), device=device)
    wrong_count=torch.zeros((), dtype=torch.long, device=device)
    sample_count=0
    amp_dtype=torch.float16 if precision=="fp16" else torch.bfloat16

    with torch.no_grad():
        for images,labels in loader:
            images=images.to(device, non_blocking=True)
            labels=labels.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=precision!="fp32"):
                logits=model(images)
                loss=criterion(logits,labels)

            predictions=logits.argmax(dim=1)
            wrong_count+=(predictions!=labels).sum()

            batch_size=images.size(0)
            loss_sum+=loss.detach()*batch_size
            sample_count+=batch_size

        avg_loss=loss_sum.item()/sample_count
        error_rate=wrong_count.item()/sample_count
    return avg_loss,error_rate

