"""Reconstruct legacy intranode DeepEP's unsplit receive order from two dispatch handles."""

from dataclasses import dataclass

import torch

from halo.kernels.moe_chunk_merge import can_join, join_chunk_grads, join_chunks


@dataclass
class TwoChunkLayout:
    handles: tuple
    sends: tuple[int, int]
    receives: tuple[int, int]
    to_full: torch.Tensor
    to_halves: torch.Tensor
    fused: bool = False

    @classmethod
    def merge(cls, chunks, sends, rank):
        # DeepEP af9a040, intranode.cu: receiver offset = source-rank prefix + channel prefix.
        # Channels partition contiguous source tokens. Every source sends its first half before its second.
        handles = tuple(chunk[3] for chunk in chunks)
        receives = tuple(chunk[0].size(0) for chunk in chunks)
        counts = tuple(a + b for a, b in zip(chunks[0][4], chunks[1][4], strict=True))
        if can_join(chunks, rank):
            x, ids, weights, order, inverse = join_chunks(chunks, rank)
            return x, ids, weights, cls(handles, sends, receives, order, inverse, True), counts
        ends1, ends2 = (handle[0][:, rank].long().contiguous() for handle in handles)
        row = torch.arange(sum(receives), device=ends1.device)
        sender = torch.searchsorted(ends1 + ends2, row, right=True)
        prior2 = torch.cat((ends2.new_zeros(1), ends2))[:-1].index_select(0, sender)
        end1 = ends1.index_select(0, sender)
        to_full = torch.where(row < end1 + prior2, row - prior2, receives[0] + row - end1)
        to_halves = torch.empty_like(row).scatter_(0, to_full, row)
        layout = cls(handles, sends, receives, to_full, to_halves)
        x, ids, weights = (layout.join_received(parts) for parts in zip(chunks[0][:3], chunks[1][:3], strict=True))
        return x, ids, weights, layout, counts

    def join_received(self, parts):
        return torch.cat(parts).index_select(0, self.to_full)

    def reverse_dispatch(self, backend, dy):
        pieces = dy.split(self.sends)
        received = []
        for piece, handle in zip(pieces, self.handles, strict=True):
            if piece.size(0) == 0:
                piece = piece.new_zeros((1, piece.size(1)))  # forward supplied a dummy, with no routes
            received.append(backend.combine_backward(piece.contiguous(), handle))
        if self.fused and all(
            x.is_contiguous() and x.shape == (n, 2048) and x.dtype == torch.bfloat16
            for x, n in zip(received, self.receives, strict=True)
        ):
            return join_chunk_grads(*received, self.to_full)
        return self.join_received(received)

    def reverse_combine(self, backend, dx, dw, *, asynchronous):
        xs = dx.index_select(0, self.to_halves).split(self.receives)
        ws = dw.index_select(0, self.to_halves).split(self.receives) if dw is not None else (None, None)
        if asynchronous:
            pieces = []
            try:
                for x, w, h in zip(xs, ws, self.handles, strict=True):
                    pieces.append(backend.dispatch_backward_async(x, w, h))
                # The single-bank weight reduction runs while the native comm stream finishes these combines.
                outputs = tuple(t.new_empty((sum(self.sends), *t.shape[1:])) for t in pieces[0][:2])
                done = _JoinAfterCombine(pieces, self.sends, outputs)
            except BaseException:
                for _, _, event in pieces:
                    event.current_stream_wait()
                raise
            return *outputs, done

        pieces = [backend.dispatch_backward(x, w, h) for x, w, h in zip(xs, ws, self.handles, strict=True)]
        return tuple(
            torch.cat([p[i][:n] for p, n in zip(pieces, self.sends, strict=True)])
            if pieces[0][i] is not None
            else None
            for i in (0, 1)
        )


@dataclass
class _JoinAfterCombine:
    pieces: list
    sends: tuple[int, int]
    outputs: tuple

    def current_stream_wait(self):
        for _, _, event in self.pieces:
            event.current_stream_wait()
        for i, dest in enumerate(self.outputs):
            torch.cat([p[i][:n] for p, n in zip(self.pieces, self.sends, strict=True)], out=dest)
