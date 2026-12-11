// AudioWorklet player: plays queued PCM chunks (Float32, context sample rate) gap-free.
// Messages in:  {type:"chunk", gen, samples}   queue audio of generation `gen`
//               {type:"pause"} / {type:"resume"}  barge-in fast path: output silence but keep the queue
//               {type:"flush", gen}           stop now and drop `gen` (confirmed barge-in / cancel)
// Messages out: {type:"started", gen}  when the first sample of a generation is actually output
//               {type:"idle"}          when the queue drains
//               {type:"flushed", gen, playedSamples}  after a flush (how much of `gen` was heard)
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];         // [{gen, samples, offset}]
    this.currentGen = -1;
    this.played = new Map(); // gen -> samples played
    this.playing = false;
    this.paused = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "chunk") {
        this.queue.push({ gen: m.gen, samples: m.samples, offset: 0 });
      } else if (m.type === "pause") {
        this.paused = true;
      } else if (m.type === "resume") {
        this.paused = false;
      } else if (m.type === "flush") {
        const gen = m.gen !== undefined ? m.gen : this.currentGen;
        this.queue = this.queue.filter((c) => c.gen !== gen);
        this.paused = false;
        if (!this.queue.length) this.playing = false;
        this.port.postMessage({ type: "flushed", gen, playedSamples: this.played.get(gen) || 0 });
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (this.paused) {   // silence from the very next render quantum (2.7 ms at 48 kHz)
      out.fill(0);
      return true;
    }
    let i = 0;
    while (i < out.length && this.queue.length) {
      const head = this.queue[0];
      if (head.gen !== this.currentGen) {
        this.currentGen = head.gen;
        this.port.postMessage({ type: "started", gen: head.gen });
      }
      const n = Math.min(out.length - i, head.samples.length - head.offset);
      out.set(head.samples.subarray(head.offset, head.offset + n), i);
      head.offset += n;
      i += n;
      this.played.set(head.gen, (this.played.get(head.gen) || 0) + n);
      if (head.offset >= head.samples.length) this.queue.shift();
      this.playing = true;
    }
    if (i < out.length) {
      out.fill(0, i);
      if (this.playing && !this.queue.length) {
        this.playing = false;
        this.port.postMessage({ type: "idle" });
      }
    }
    return true;
  }
}

registerProcessor("player-processor", PlayerProcessor);
