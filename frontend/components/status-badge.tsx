import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { RunStatus } from "@/lib/types";

const STYLE: Record<RunStatus, string> = {
  created: "bg-muted text-muted-foreground",
  running: "bg-blue-500/15 text-blue-700 dark:text-blue-300",
  completed: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
  failed: "bg-red-500/15 text-red-700 dark:text-red-300",
  cancelled: "bg-amber-500/15 text-amber-700 dark:text-amber-300",
  interrupted: "bg-amber-500/15 text-amber-700 dark:text-amber-300",
};

export function StatusBadge({ status }: { status: RunStatus }) {
  return (
    <Badge variant="secondary" className={cn("capitalize", STYLE[status])}>
      {status === "running" && <span className="size-1.5 animate-pulse rounded-full bg-current" />}
      {status}
    </Badge>
  );
}
