import type { JobStatus } from "../api/types";

export function JobBar({ job }: { job: JobStatus | null }) {
  if (!job) return null;
  const pct = Math.round(job.progress * 100);
  return (
    <div className={`job job-${job.status}`}>
      <div className="job-track">
        <div className="job-fill" style={{ width: `${pct}%` }} />
      </div>
      <span>
        {job.status === "failed" ? (
          `Error: ${job.error}`
        ) : (
          <>
            {job.message} ({pct}%)
          </>
        )}
      </span>
    </div>
  );
}
