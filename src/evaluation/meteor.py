"""Run the author's METEOR 1.5 stdio protocol with bounded subprocess lifetime."""
from pathlib import Path
import subprocess
import tempfile
from threading import Timer


class Meteor:
    def __init__(self, jar, paraphrase, workdir=None, timeout=180):
        self.jar = Path(jar).resolve()
        self.paraphrase = Path(paraphrase).resolve()
        self.workdir = workdir
        self.timeout = timeout

    def compute_score(self, references, hypotheses):
        command = ["java", "-Xms64m", "-Xmx1G", "-XX:+UseSerialGC", "-jar", str(self.jar),
                   "-", "-", "-stdio", "-l", "en", "-norm", "-a", str(self.paraphrase)]
        # 将错误输出存到临时文件，便于在失败时收集 Java 的诊断信息。
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stderr:
            with subprocess.Popen(command, cwd=self.workdir, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=stderr, text=True,
                                  encoding="utf-8") as process:
                # 子进程无响应时，终止进程以解除阻塞的读取。
                timer = Timer(self.timeout, process.kill)
                timer.start()
                try:
                    # SCORE 逐样本获取统计量，EVAL 用这些统计量返回逐对分数和整体分数。
                    stats = []
                    for refs, (caption,) in zip(references, hypotheses, strict=True):
                        caption = caption.replace("|||", "").replace("  ", " ")
                        process.stdin.write(" ||| ".join(("SCORE", *refs, caption)) + "\n")
                        process.stdin.flush()
                        stats.append(self.read_line(process))
                    process.stdin.write(" ||| ".join(("EVAL", *stats)) + "\n")
                    process.stdin.flush()
                    per_pair = [float(self.read_line(process)) for _ in stats]
                    overall = float(self.read_line(process))
                    return overall, per_pair
                except (OSError, ValueError, RuntimeError) as error:
                    stderr.seek(0)
                    raise RuntimeError(f"METEOR stdio failed: {error}; {stderr.read().strip()}") from error
                finally:
                    timer.cancel()
                    if process.poll() is None:
                        process.kill()

    @staticmethod
    def read_line(process):
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("Java stopped responding or exceeded the scoring timeout")
        return line.strip()
