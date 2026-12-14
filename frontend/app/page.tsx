import { Suspense } from "react";
import { Builder } from "@/components/builder";

export default function Page() {
  return (
    <Suspense>
      <Builder />
    </Suspense>
  );
}
