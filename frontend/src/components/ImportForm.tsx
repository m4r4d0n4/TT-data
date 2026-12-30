import { useState } from "react";
import { api } from "../api/client";

interface Props {
  onCreated: (sourceId: string, jobId: string) => void;
}

export function ImportForm({ onCreated }: Props) {
  const [url, setUrl] = useState("");
  const [height, setHeight] = useState(360);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function upload(file?: File) {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/upload?name="+encodeURIComponent(file.name), {
        method:"POST", headers:{"Content-Type":"application/octet-stream"}, body:file,
      });
      const result = await res.json();
      if (!res.ok) throw Error(result.detail);
      onCreated(result.source.id,result.job.job_id);
    } catch (e) { setError(String(e)); }
    finally { setBusy(false); }
  }

  return (
    <form
      className="import"
      onDragOver={e=>e.preventDefault()}
      onDrop={e=>{ e.preventDefault(); void upload(e.dataTransfer.files[0]); }}
      onSubmit={async (e) => {
        e.preventDefault();
        if (!url.trim()) return;
        setBusy(true);
        setError(null);
        try {
          const res = await api.createSource(url.trim(), height);
          setUrl("");
          onCreated(res.source.id, res.job.job_id);
        } catch (err) {
          setError(String(err));
        } finally {
          setBusy(false);
        }
      }}
    >
      <label className="drop-video">
        {busy ? "Preparando vídeo…" : "Elige un vídeo o suéltalo aquí"}
        <input type="file" disabled={busy} accept=".mp4,.mov,.webm,.m4v"
          onChange={e=>{void upload(e.target.files?.[0]); e.target.value="";}}/>
      </label>
      <input
        aria-label="Enlace de YouTube o ruta en el ordenador" placeholder="Enlace de YouTube" autoCapitalize="none" autoCorrect="off"
        value={url}
        onChange={(e) => setUrl(e.target.value)}
      />
      <div className="row">
        <details><summary>Opciones</summary><p>También puedes pegar una ruta del ordenador.</p><select
          value={height}
          onChange={(e) => setHeight(Number(e.target.value))}
          title="Resolución de la vista previa"
        >
          <option value={144}>Vista previa 144p (mínimo)</option>
          <option value={240}>Vista previa 240p</option>
          <option value={360}>Vista previa 360p</option>
          <option value={480}>Vista previa 480p</option>
        </select></details>
        <button className="primary" disabled={busy}>
          {busy ? "Preparando…" : "Continuar"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </form>
  );
}
