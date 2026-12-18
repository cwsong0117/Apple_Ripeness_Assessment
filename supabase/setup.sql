-- Apple Ripeness Assessment: tables and storage for signed-in users' history.
--
-- Run once in your Supabase project: SQL Editor -> New query -> paste -> Run.
-- Running it again is safe: it keeps existing tables and data, and
-- recreates the access rules.
--
-- Each signed-in user can see, add and delete only their own analyses and
-- images. Guests save nothing.

-- One row per analysed image.
create table if not exists public.analyses (
  id uuid primary key,
  user_id uuid not null references auth.users (id) on delete cascade,
  image_path text not null,
  input_method text not null,
  apple_count integer not null,
  detection_message text,
  created_at timestamptz not null default now()
);

-- One row per fruit found in an image.
create table if not exists public.analysis_results (
  id uuid primary key default gen_random_uuid(),
  analysis_id uuid not null references public.analyses (id) on delete cascade,
  apple_number integer not null,
  ripeness_label text not null, -- free text: apples store "Ripe", bananas "Banana: Ripe"
  confidence double precision,
  probabilities jsonb,
  classification_error text
);

create index if not exists analyses_user_id_created_at_idx
  on public.analyses (user_id, created_at desc);
create index if not exists analysis_results_analysis_id_idx
  on public.analysis_results (analysis_id);

grant select, insert, delete on public.analyses to authenticated;
grant select, insert on public.analysis_results to authenticated;

alter table public.analyses enable row level security;
alter table public.analysis_results enable row level security;

drop policy if exists "Users read their own analyses" on public.analyses;
create policy "Users read their own analyses" on public.analyses
  for select to authenticated
  using (user_id = (select auth.uid()));

drop policy if exists "Users add their own analyses" on public.analyses;
create policy "Users add their own analyses" on public.analyses
  for insert to authenticated
  with check (user_id = (select auth.uid()));

-- The app deletes an analysis it could not finish saving.
drop policy if exists "Users delete their own analyses" on public.analyses;
create policy "Users delete their own analyses" on public.analyses
  for delete to authenticated
  using (user_id = (select auth.uid()));

drop policy if exists "Users read results of their own analyses" on public.analysis_results;
create policy "Users read results of their own analyses" on public.analysis_results
  for select to authenticated
  using (exists (
    select 1 from public.analyses
    where analyses.id = analysis_results.analysis_id
      and analyses.user_id = (select auth.uid())
  ));

drop policy if exists "Users add results to their own analyses" on public.analysis_results;
create policy "Users add results to their own analyses" on public.analysis_results
  for insert to authenticated
  with check (exists (
    select 1 from public.analyses
    where analyses.id = analysis_results.analysis_id
      and analyses.user_id = (select auth.uid())
  ));

-- Private bucket for the original images, saved as <user id>/<analysis id>/original.jpg|png.
insert into storage.buckets (id, name, public, allowed_mime_types)
values ('apple-images', 'apple-images', false, array['image/jpeg', 'image/png'])
on conflict (id) do nothing;

drop policy if exists "Users upload their own analysis images" on storage.objects;
create policy "Users upload their own analysis images" on storage.objects
  for insert to authenticated
  with check (
    bucket_id = 'apple-images'
    and (storage.foldername(name))[1] = (select auth.jwt()->>'sub')
  );

drop policy if exists "Users read their own analysis images" on storage.objects;
create policy "Users read their own analysis images" on storage.objects
  for select to authenticated
  using (
    bucket_id = 'apple-images'
    and (storage.foldername(name))[1] = (select auth.jwt()->>'sub')
  );

-- The app removes an image whose analysis it could not save.
drop policy if exists "Users delete their own analysis images" on storage.objects;
create policy "Users delete their own analysis images" on storage.objects
  for delete to authenticated
  using (
    bucket_id = 'apple-images'
    and (storage.foldername(name))[1] = (select auth.jwt()->>'sub')
  );

-- Let the app see the new tables straight away.
notify pgrst, 'reload schema';
