import { useEffect, useState } from "react";
import { fetchHealth } from "../lib/api";
import { WarningIcon } from "./Icons";

// Shown only when the API is unreachable; a healthy server needs no status.
export function HealthBadge() {
  const [down, setDown] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth().catch(() => active && setDown(true));
    return () => {
      active = false;
    };
  }, []);

  if (!down) return null;
  return (
    <span role="alert" className="status-pill text-danger">
      <WarningIcon />
      Can&apos;t reach the server
    </span>
  );
}
