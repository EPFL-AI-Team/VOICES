import random
from torch.utils.data import Sampler

class BucketBatchSampler(Sampler):
    """
    Stochastic bucketing to minimize padding while maintaining randomness.
    Groups similar sequence lengths together but yields the batches in a random order.
    """
    def __init__(self, dataset, batch_size, megabatch_mult=100):
        self.dataset = dataset
        self.batch_size = batch_size
        self.megabatch_size = batch_size * megabatch_mult

        self.lengths = [len(entry["char"]) for entry in self.dataset.data]

    def __iter__(self):
        # Create a list of all indices
        indices = list(range(len(self.dataset)))
        
        # Shuffle globally first
        random.shuffle(indices)
        
        # Break into megabatches
        megabatches = [
            indices[i : i + self.megabatch_size] 
            for i in range(0, len(indices), self.megabatch_size)
        ]
        
        batches = []
        for mb in megabatches:
            # Sort the megabatch by sequence length
            mb.sort(key=lambda idx: self.lengths[idx])
            
            # Split the sorted megabatch into actual training batches
            for i in range(0, len(mb), self.batch_size):
                batches.append(mb[i : i + self.batch_size])
                
        # Shuffle the final batches so epoch progress isn't tied to sequence length
        random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        # Round up on the number of batches
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size