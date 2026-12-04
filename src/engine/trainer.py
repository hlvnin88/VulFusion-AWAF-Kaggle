
import os
import time
import torch

from torch import nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.metrics import compute_metrics
from src.progress import emit, ProgressTracker, component, stage


class EarlyStopping:

    def __init__(self, patience=3, min_delta=1e-4):

        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.count = 0
        self.stop = False

    def step(self, value):

        if value < self.best - self.min_delta:

            self.best = value
            self.count = 0

            return True

        self.count += 1

        if self.count >= self.patience:

            self.stop = True

        return False


def run_epoch(
    model,
    loader,
    device,
    criterion,
    optimizer=None,
    scheduler=None,
    phase=None,
    epoch=1,
    max_epochs=1,
    amp=False,
    scaler=None
):

    training = optimizer is not None

    phase = phase or (
        "Training" if training else "Evaluation"
    )

    model.train(training)

    tracker = ProgressTracker(
        phase,
        len(loader)
    )

    total_loss = 0.0
    total_samples = 0
    correct = 0

    y_true = []
    y_prob = []

    amp = (
        bool(amp)
        and str(device).startswith("cuda")
    )

    last_report = 0.0

    for batch_index, batch in enumerate(loader, 1):
        os.environ["FCRM_TRACE_BATCH"] = "1" if batch_index == 1 else "0"

        ids_c = batch["input_ids_c"].to(device)
        msk_c = batch["attention_mask_c"].to(device)

        ids_g = batch["input_ids_g"].to(device)
        msk_g = batch["attention_mask_g"].to(device)
        pos_g = batch["position_idx_g"].to(device)

        y = batch["label"].to(device)

        if training:

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp
            ):

                logits = model(
                    ids_c,
                    msk_c,
                    ids_g,
                    msk_g,
                    pos_g
                )

                with component("Calculate classification loss", logits):
                    loss = criterion(logits, y)

            if training:

                if amp:

                    with component("Backward pass", logits):
                        scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        1.0
                    )

                    old_scale = scaler.get_scale()

                    with component("Optimizer update", logits):
                        scaler.step(optimizer)
                        scaler.update()

                    if (
                        scheduler is not None
                        and scaler.get_scale() >= old_scale
                    ):

                        scheduler.step()

                else:

                    with component("Backward pass", logits):
                        loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        1.0
                    )

                    with component("Optimizer update", logits):
                        optimizer.step()

                    if scheduler is not None:

                        scheduler.step()

        batch_size = y.size(0)

        total_samples += batch_size

        total_loss += (
            loss.item() * batch_size
        )

        predictions = logits.argmax(dim=-1)

        correct += (
            predictions == y
        ).sum().item()

        probabilities = torch.softmax(
            logits.detach().float(),
            dim=-1
        )[:, 1]

        y_prob.extend(
            probabilities.cpu().tolist()
        )

        y_true.extend(
            y.detach().cpu().tolist()
        )

        now = time.monotonic()

        if (
            now - last_report >= 1
            or batch_index == len(loader)
        ):

            tracker.update(
                batch_index,
                epoch=epoch,
                max_epochs=max_epochs,
                samples=total_samples,
                loss=total_loss / total_samples,
                accuracy=correct / total_samples
            )

            last_report = now

    os.environ["FCRM_TRACE_BATCH"] = "0"
    avg_loss = total_loss / max(total_samples, 1)

    metrics = compute_metrics(
        y_true,
        y_prob
    )

    tracker.finish()

    return avg_loss, metrics


def train_engine(
    model,
    train_loader,
    val_loader,
    train_cfg,
    device,
    ckpt_path
):

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"]
    )

    epochs = int(train_cfg["epochs"])

    total_steps = max(
        len(train_loader) * epochs,
        1
    )

    warmup_steps = int(
        train_cfg["warmup_ratio"]
        * total_steps
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        warmup_steps,
        total_steps
    )

    amp = (
        train_cfg.get("mixed_precision", False)
        and str(device).startswith("cuda")
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp
    )

    stopper = EarlyStopping(
        train_cfg["early_stopping_patience"],
        train_cfg["min_delta"]
    )

    os.makedirs(
        os.path.dirname(ckpt_path) or ".",
        exist_ok=True
    )

    best_epoch = None

    training_started = time.monotonic()

    emit(
        "training_start",
        max_epochs=epochs,
        train_batches=len(train_loader),
        validation_batches=len(val_loader),
        mixed_precision=amp
    )

    for epoch in range(1, epochs + 1):

        epoch_started = time.monotonic()

        emit(
            "epoch_start",
            epoch=epoch,
            max_epochs=epochs
        )

        train_loss, train_metrics = run_epoch(
            model,
            train_loader,
            device,
            criterion,
            optimizer,
            scheduler,
            phase="Training",
            epoch=epoch,
            max_epochs=epochs,
            amp=amp,
            scaler=scaler
        )

        val_loss, val_metrics = run_epoch(
            model,
            val_loader,
            device,
            criterion,
            phase="Validation",
            epoch=epoch,
            max_epochs=epochs,
            amp=amp
        )

        improved = stopper.step(
            -val_metrics["f1"]
        )

        if improved:

            emit("checkpoint_start", epoch=epoch)

            torch.save((model.module if isinstance(model, nn.DataParallel) else model).state_dict(), ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)

            best_epoch = epoch

            emit(
                "checkpoint_saved",
                epoch=epoch,
                validation_f1=val_metrics["f1"],
                path=ckpt_path
            )

        epoch_duration = (
            time.monotonic() - epoch_started
        )

        elapsed = (
            time.monotonic() - training_started
        )

        eta = (
            elapsed / epoch
            * (epochs - epoch)
        )

        emit(
            "epoch_end",
            epoch=epoch,
            max_epochs=epochs,
            duration=epoch_duration,
            elapsed=elapsed,
            eta=eta,
            train_loss=float(train_loss),
            train_accuracy=float(
                train_metrics["accuracy"]
            ),
            validation_loss=float(val_loss),
            validation_f1=float(
                val_metrics["f1"]
            ),
            validation_mcc=float(
                val_metrics["mcc"]
            ),
            best_epoch=best_epoch,
            early_stopping_counter=stopper.count
        )

        if stopper.stop:

            emit(
                "early_stopping",
                epoch=epoch,
                best_epoch=best_epoch
            )

            break

    if best_epoch is None:

        raise RuntimeError(
            "No valid best checkpoint was produced."
        )

    emit(
        "checkpoint_loading",
        best_epoch=best_epoch
    )

    (model.module if isinstance(model, nn.DataParallel) else model).load_state_dict(
        torch.load(
            ckpt_path,
            map_location=device
        )
    )

    emit(
        "training_end",
        best_epoch=best_epoch,
        elapsed=time.monotonic() - training_started
    )

    return model


@torch.no_grad()
def evaluate(model, test_loader, device):

    criterion = nn.CrossEntropyLoss()

    emit(
        "test_start",
        total_batches=len(test_loader)
    )

    loss, metrics = run_epoch(
        model,
        test_loader,
        device,
        criterion,
        phase="Testing"
    )

    emit(
        "test_end",
        loss=float(loss),
        metrics={
            key: float(value)
            for key, value in metrics.items()
        }
    )

    return loss, metrics
