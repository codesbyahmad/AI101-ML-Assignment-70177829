"""GRU encoder-decoder with Bahdanau attention (shared by C1 translation and C2 summarisation).

Special ids used by both notebooks: pad = 0, bos = 1, eos = 2, unk = 3.
"""
import os, time, random
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid, pad=0, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=pad)
        self.rnn = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hid * 2, hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, src, src_len):
        x = self.drop(self.emb(src))
        packed = nn.utils.rnn.pack_padded_sequence(x, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h = torch.tanh(self.fc(torch.cat([h[-2], h[-1]], dim=1)))      # (B, hid)
        return out, h                                                  # out: (B, S, 2*hid)


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W = nn.Linear(enc_dim, attn_dim, bias=False)
        self.U = nn.Linear(dec_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h, enc_out, mask):
        score = self.v(torch.tanh(self.W(enc_out) + self.U(h).unsqueeze(1))).squeeze(2)   # (B, S)
        score = score.masked_fill(~mask, -1e9)
        a = F.softmax(score, dim=1)
        ctx = torch.bmm(a.unsqueeze(1), enc_out).squeeze(1)                              # (B, enc_dim)
        return ctx, a


class Decoder(nn.Module):
    def __init__(self, vocab, emb, hid, enc_dim, pad=0, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=pad)
        self.attn = BahdanauAttention(enc_dim, hid, hid)
        self.rnn = nn.GRUCell(emb + enc_dim, hid)
        self.out = nn.Linear(hid + enc_dim + emb, vocab)
        self.drop = nn.Dropout(dropout)

    def step(self, tok, h, enc_out, mask):
        e = self.drop(self.emb(tok))
        ctx, a = self.attn(h, enc_out, mask)
        h = self.rnn(torch.cat([e, ctx], dim=1), h)
        logits = self.out(torch.cat([h, ctx, e], dim=1))
        return logits, h, a


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb=256, hid=512, pad=0, bos=1, eos=2, dropout=0.3):
        super().__init__()
        self.pad, self.bos, self.eos = pad, bos, eos
        self.enc = Encoder(src_vocab, emb, hid, pad, dropout)
        self.dec = Decoder(tgt_vocab, emb, hid, hid * 2, pad, dropout)

    def encode(self, src, src_len):
        out, h = self.enc(src, src_len)
        return out, h, (src != self.pad)

    def forward(self, src, src_len, tgt, tf_ratio=1.0):
        """Teacher forcing (tf_ratio = 1.0). tgt: (B, T) starting with bos and ending with eos. Returns (B, T-1, V)."""
        out, h, mask = self.encode(src, src_len)
        tok, logits = tgt[:, 0], []
        for t in range(1, tgt.size(1)):
            lg, h, _ = self.dec.step(tok, h, out, mask)
            logits.append(lg)
            tok = tgt[:, t] if random.random() < tf_ratio else lg.argmax(1)
        return torch.stack(logits, dim=1)


def collate_fn(batch, pad=0):
    """batch: list of (src_ids, tgt_ids). Returns padded src, src_len, tgt."""
    src = [torch.tensor(s, dtype=torch.long) for s, _ in batch]
    tgt = [torch.tensor(t, dtype=torch.long) for _, t in batch]
    src_len = torch.tensor([len(s) for s in src])
    src = nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=pad)
    tgt = nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=pad)
    return src, src_len, tgt


def _epoch_loss(model, dl, device, crit):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for src, sl, tgt in dl:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, sl, tgt)
            tot += crit(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item()
            n += 1
    return tot / max(n, 1)


def fit(model, train_dl, val_dl, device, epochs=15, lr=1e-3, patience=3, ckpt_path="data/checkpoints/model.pt", pad=0, clip=1.0):
    """Train with teacher forcing and early stopping on validation loss. Saves a checkpoint every epoch
    (<ckpt_path>) and the best model (<ckpt_path with _best>). Reloads the best weights at the end."""
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    best_path = ckpt_path.replace(".pt", "_best.pt")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(ignore_index=pad)
    hist, best, bad = [], float("inf"), 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for src, sl, tgt in train_dl:
            src, tgt = src.to(device), tgt.to(device)
            opt.zero_grad()
            logits = model(src, sl, tgt)
            loss = crit(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item()
            n += 1
        tr, va = tot / max(n, 1), _epoch_loss(model, val_dl, device, crit)
        hist.append({"epoch": ep, "train_loss": tr, "val_loss": va, "seconds": time.time() - t0})
        print(f"epoch {ep:2d} | train {tr:.4f} | val {va:.4f} | {hist[-1]['seconds']:.0f}s", flush=True)
        torch.save(model.state_dict(), ckpt_path)
        if va < best - 1e-4:
            best, bad = va, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break
    model.load_state_dict(torch.load(best_path, map_location=device))
    return hist


def _pad_batch(id_lists, device, pad=0):
    lens = torch.tensor([len(x) for x in id_lists])
    t = nn.utils.rnn.pad_sequence([torch.tensor(x, dtype=torch.long) for x in id_lists], batch_first=True, padding_value=pad)
    return t.to(device), lens


@torch.no_grad()
def translate_greedy(model, id_lists, device, bs=64, max_len=64, return_attn=False):
    """Greedy decoding. id_lists: source id lists (already ending with eos). Returns list of id lists (eos removed)."""
    model.eval()
    results, attns = [], []
    for i in range(0, len(id_lists), bs):
        src, sl = _pad_batch(id_lists[i:i + bs], device, model.pad)
        out, h, mask = model.encode(src, sl)
        B = src.size(0)
        tok = torch.full((B,), model.bos, dtype=torch.long, device=device)
        steps, att = [], []
        done = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_len):
            lg, h, a = model.dec.step(tok, h, out, mask)
            tok = lg.argmax(1)
            steps.append(tok)
            att.append(a)
            done |= tok == model.eos
            if bool(done.all()):
                break
        seqs = torch.stack(steps, dim=1).tolist()
        for r in seqs:
            results.append(r[:r.index(model.eos)] if model.eos in r else r)
        if return_attn:
            attns.append(torch.stack(att, dim=1).cpu())          # (B, T_out, S)
    return (results, attns) if return_attn else results


@torch.no_grad()
def beam_search(model, ids, device, k=4, max_len=64):
    """Beam search for ONE source sentence (list of ids ending with eos). Length-normalised score."""
    model.eval()
    src, sl = _pad_batch([ids], device, model.pad)
    out, h, mask = model.encode(src, sl)
    beams, finished = [(0.0, [model.bos], h)], []
    for _ in range(max_len):
        cand = []
        for score, seq, hh in beams:
            tok = torch.tensor([seq[-1]], device=device)
            lg, h2, _ = model.dec.step(tok, hh, out, mask)
            lp = F.log_softmax(lg, dim=1)[0]
            top_lp, top_i = lp.topk(k)
            for l, i in zip(top_lp.tolist(), top_i.tolist()):
                cand.append((score + l, seq + [i], h2))
        cand.sort(key=lambda x: x[0], reverse=True)
        beams = []
        for c in cand:
            if c[1][-1] == model.eos:
                finished.append(c)
            else:
                beams.append(c)
            if len(beams) == k:
                break
        if len(finished) >= k or not beams:
            break
    if not finished:
        finished = beams
    best = max(finished, key=lambda x: x[0] / max(len(x[1]) - 1, 1))[1][1:]
    return best[:best.index(model.eos)] if model.eos in best else best
