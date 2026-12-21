"""01 §6–9。特殊域输入的声明核验只在适配层执行，核心不接收元数据与账本。"""
import numpy as np

from ledger.usage import latest_cutoff_in
from model.activity import check_activity
from model.columns import ColumnPlan
from model.errors import ModelError, TrainError
from model.listens import check_listens
from model.repertoire import check_repertoire
from model.repertoire_layout import check_windows
from panel_io.session import check_session


def columns(primary, task, cfg):
    if cfg.hierarchy != "off":
        from panel_io.item_context import check_days, check_context
        check_days(primary)
        if cfg.hierarchy == "context":
            check_context(primary)
    check_session(primary, task, cfg.behavior)
    check_listens(primary, task, cfg.listen_mode)
    check_activity(primary, task, cfg.activity, cfg.daily_encoder,
                   return_days=cfg.needs_daily_counts)
    return ColumnPlan.from_meta(primary, with_lags=cfg.pwm != "off")


def check_training(metas, cfg, *, initialize):
    for meta in metas:
        check_repertoire(meta, cfg.repertoire, cfg.direct, cfg.taste, role="train")
    if cfg.repertoire != "off":
        check_windows(metas, tasks=cfg.tasks, train_ends=cfg.repertoire_train_ends)
        if initialize:
            raise TrainError("01 §9：复听对照从头训练，不继承其他模型的截止期和留出用户")


def check_inference(meta, task, cfg, data_usage):
    check_repertoire(meta, cfg.repertoire, cfg.direct, cfg.taste, role="inference")
    if cfg.repertoire_train_ends:
        from model.repertoire_layout import check_forecast

        if cfg.repertoire == "off":
            raise ModelError("01 §9：复听模型配置与训练末周不一致")
        check_forecast(meta, cfg.tasks, cfg.repertoire_train_ends, data_usage)
    elif cfg.repertoire != "off":
        from panel_io.repertoire import LAST_FEATURE

        if meta.feature_end != LAST_FEATURE or latest_cutoff_in(data_usage) != LAST_FEATURE:
            raise ModelError("01 §9：早期三窗复听模型只能在训练截止期对应的下一窗推理")


def routing_summary(model, reader, device):
    """只汇总验证用户的专家权重，补位用户不参与统计。"""
    from model.loop import iter_tensor_batches

    if reader is None or getattr(model, "moe", None) is None:
        return None
    model.eval()
    values = []
    for batch in iter_tensor_batches(reader, device):
        gates = model.moe.weights(batch.numeric, batch.present).cpu().numpy()
        values.append(gates[batch.pad_mask.cpu().numpy() > 0])
    scores = np.concatenate(values)
    winners = scores.argmax(1)
    return dict(n_users=len(scores), mean=scores.mean(0).tolist(), std=scores.std(0).tolist(),
                top_count=[int((winners == i).sum()) for i in range(scores.shape[1])])
