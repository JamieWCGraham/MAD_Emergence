import { Suspense } from "react";
import { ComparePage } from "@/components/compare-page";

export default function Page() {
  return (
    <Suspense>
      <ComparePage />
    </Suspense>
  );
}
