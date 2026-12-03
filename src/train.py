"""Training pipeline bersama. Pemilik: Ryan (S3). Dipakai S1, S3, S4, S5.

Kontrak:
    fit(model_name, cfg) -> (metrics, probs, model)
      cfg: dict dengan family, seed, epochs, batch_size, lr, aug, loss, ... (default: 224 px, AdamW, cosine, AMP; B0 6 epoch untuk perbandingan, 8 epoch untuk model final)
      metrics: metrics.evaluate(y_val, p_val, "val") | metrics.evaluate(y_test, p_test, "test") (digabung)
      probs: {"val": array (N,39), "test": array (M,39)}
    Tiap epoch panggil runlog.log_epoch(epoch=..., train_loss=..., val_macro_f1=...).
"""


def fit(model_name, cfg):
    raise NotImplementedError("TODO (Ryan): timm + AdamW + cosine + AMP, early stopping pada val macro-F1")
