-- CreateEnum
CREATE TYPE "PostStatus" AS ENUM ('SUCCESS', 'FAILED', 'SKIPPED');

-- CreateTable
CREATE TABLE "InstagramAccount" (
    "id" TEXT NOT NULL,
    "username" TEXT NOT NULL,
    "niche" TEXT,
    "active" BOOLEAN NOT NULL DEFAULT true,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "InstagramAccount_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "TikTokSource" (
    "id" TEXT NOT NULL,
    "instagramAccountId" TEXT NOT NULL,
    "handle" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "TikTokSource_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "PostedVideo" (
    "id" TEXT NOT NULL,
    "instagramAccountId" TEXT NOT NULL,
    "tiktokSourceId" TEXT NOT NULL,
    "tiktokPostId" TEXT NOT NULL,
    "caption" TEXT,
    "title" TEXT,
    "hashtags" TEXT,
    "downloadedPath" TEXT,
    "transformedPath" TEXT,
    "status" "PostStatus" NOT NULL DEFAULT 'SUCCESS',
    "errorMessage" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "firstPostedAt" TIMESTAMP(3),

    CONSTRAINT "PostedVideo_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "InstagramAccount_username_key" ON "InstagramAccount"("username");

-- CreateIndex
CREATE INDEX "TikTokSource_instagramAccountId_idx" ON "TikTokSource"("instagramAccountId");

-- CreateIndex
CREATE UNIQUE INDEX "TikTokSource_instagramAccountId_handle_key" ON "TikTokSource"("instagramAccountId", "handle");

-- CreateIndex
CREATE UNIQUE INDEX "PostedVideo_instagramAccountId_tiktokPostId_key" ON "PostedVideo"("instagramAccountId", "tiktokPostId");

-- AddForeignKey
ALTER TABLE "TikTokSource" ADD CONSTRAINT "TikTokSource_instagramAccountId_fkey" FOREIGN KEY ("instagramAccountId") REFERENCES "InstagramAccount"("id") ON DELETE RESTRICT ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "PostedVideo" ADD CONSTRAINT "PostedVideo_instagramAccountId_fkey" FOREIGN KEY ("instagramAccountId") REFERENCES "InstagramAccount"("id") ON DELETE RESTRICT ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "PostedVideo" ADD CONSTRAINT "PostedVideo_tiktokSourceId_fkey" FOREIGN KEY ("tiktokSourceId") REFERENCES "TikTokSource"("id") ON DELETE RESTRICT ON UPDATE CASCADE;
