import { useEffect, useState } from "react";
import { ApiError, api, type YouTubeCookiesStatus } from "../api/client";

interface Props {
  onCreated: (sourceId: string, jobId: string) => void;
}

const MAX_COOKIES_BYTES = 512 * 1024;

export function ImportForm({ onCreated }: Props) {
  const [url, setUrl] = useState("");
  const [height, setHeight] = useState(360);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cookies, setCookies] = useState<YouTubeCookiesStatus>();
  const [cookieBusy, setCookieBusy] = useState(false);
  const [cookieError, setCookieError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api.youtubeCookies().then(
      status => { if (active) setCookies(status); },
      () => undefined,
    );
    return () => { active = false; };
  }, []);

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

  async function uploadCookies(file?: File) {
    if (!file || cookieBusy) return;
    setCookieError(null);
    if (file.size > MAX_COOKIES_BYTES) {
      setCookieError("El fichero cookies.txt supera 512 KB.");
      return;
    }
    setCookieBusy(true);
    try {
      const text = await file.text();
      setCookies(await api.saveYoutubeCookies(text));
    } catch (e) {
      setCookieError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setCookieBusy(false);
    }
  }

  async function removeCookies() {
    if (cookieBusy) return;
    setCookieBusy(true);
    setCookieError(null);
    try {
      setCookies(await api.deleteYoutubeCookies());
    } catch (e) {
      setCookieError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setCookieBusy(false);
    }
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
        <details><summary>Opciones</summary>
          <p>También puedes pegar una ruta del ordenador.</p>
          <select
            value={height}
            onChange={(e) => setHeight(Number(e.target.value))}
            title="Resolución de la vista previa"
          >
            <option value={144}>Vista previa 144p (mínimo)</option>
            <option value={240}>Vista previa 240p</option>
            <option value={360}>Vista previa 360p</option>
            <option value={480}>Vista previa 480p</option>
          </select>
          <div className="cookies-box">
            <strong>Sesión de YouTube (cookies.txt)</strong>
            {cookies?.source === "env" ? (
              <p className="muted small">Sesión de YouTube activa (configurada por entorno)</p>
            ) : (
              <>
                {cookies?.configured && (
                  <p className="small">
                    Sesión de YouTube activa{" "}
                    <button type="button" className="link" disabled={cookieBusy} onClick={removeCookies}>
                      Quitar
                    </button>
                  </p>
                )}
                <p className="muted small">
                  Si YouTube pide iniciar sesión, exporta tus cookies desde tu navegador (formato Netscape cookies.txt) y súbelas aquí. Se guardan solo en tu ordenador.
                </p>
                <label className="cookie-upload">
                  {cookies?.configured ? "Cambiar cookies.txt" : "Subir cookies.txt"}
                  <input
                    type="file"
                    accept=".txt,text/plain"
                    disabled={cookieBusy}
                    onChange={e => { void uploadCookies(e.target.files?.[0]); e.target.value = ""; }}
                  />
                </label>
              </>
            )}
            {cookieError && <p className="error small">{cookieError}</p>}
          </div>
        </details>
        <button className="primary" disabled={busy}>
          {busy ? "Preparando…" : "Continuar"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </form>
  );
}
