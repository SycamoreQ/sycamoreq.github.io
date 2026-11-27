import { defineCollection, z } from 'astro:content';

const notes = defineCollection({
  type: 'content',
  schema: z.object({
    title:       z.string(),
    date:        z.coerce.date(),       // accepts "YYYY-MM-DD" strings
    updated:     z.coerce.date().optional(),
    description: z.string().optional(), 
    tags:        z.array(z.string()).optional().default([]),
    draft:       z.boolean().optional().default(false),  // set true to hide
    coverImage:  z.string().optional(),
    reference:   z.string().url().optional(),
    referenceText: z.string().optional(),
  }),
});

export const collections = { notes };
