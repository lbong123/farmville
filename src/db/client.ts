import { PrismaClient } from "../../generated/prisma";

export const prisma = new PrismaClient();

// optional: handle graceful shutdown
process.on("beforeExit", async () => {
  await prisma.$disconnect();
});
