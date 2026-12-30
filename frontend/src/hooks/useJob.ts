import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { JobStatus } from "../api/types";

/** Polls a background job until it finishes; calls onDone once with the final status. */
export function useJob(jobId: string | null, onDone?: (job: JobStatus) => void) {
  const [job, setJob] = useState<JobStatus | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      return;
    }
    let cancelled = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const status = await api.job(jobId);
        if (cancelled) return;
        setJob(status);
        if (status.status === "completed" || status.status === "failed") {
          doneRef.current?.(status);
          return;
        }
      } catch {
        /* transient; retry */
      }
      timer = window.setTimeout(tick, 700);
    };
    tick();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [jobId]);

  return job;
}
